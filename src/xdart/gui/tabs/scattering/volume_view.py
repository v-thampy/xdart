"""A 3-D view of one volume: the RSM's "3D Viewer" (AUD-9 stage 2b G9).

The maintainer, 2026-10-01: "A button to bring up a 3d viewer for the entire 3d RSM volume", as one of the
"extra tools that pop up separate windows to keep the scientific view clean for now". A capability no owner had,
so a new shared component beside ``ScientificView`` (hard rule 14), not a page's own widget.

pyqtgraph's ``GLVolumeItem`` in a ``GLViewWidget``, inside a labelled bounding box, under Int's own controls: the
colour-map list and Log toggle (``shell_widgets``' shared builders, as ``ScientificView``'s top bar mounts them)
and ``IntensityControls`` for the levels, whose lower bound is also the opacity floor. The volume is coloured by
the headless ``xrd_tools.rsm.volume_render`` (colour from the map between the levels; transparent at or below the
floor and where empty), ``volume_rgba``'s bytes, through an 8-bit index volume and a 256-entry colour table.

Off the GUI thread (AUD-9 stage 2b item 6; the maintainer: "yes go ahead with both"): each draw is computed on the
shared ``LatestRequestOwner`` (``widgets/latest_request.py``: a ``SingleWorkerOwner`` and its poll timer, which
Custom Slice mounts too), and only the GL upload stays on the GUI thread. The latest draw asked for wins: a draw is
painted only if it is still the one asked for, a superseded one is cancelled and its result dropped, at most one is
computed at a time, and a draw that would show the image shown computes nothing. While one is computed the view
keeps the image it shows and says so. A Log or levels change makes a new index; a colour-map change applies the new
table to the index kept with the image. ``release`` (the window closed) drops a draw still computing when it
returns, and ``shutdown`` closes the worker as the page's other owners close (PENDING while a draw runs).

Contract, unlike ``ScientificView``'s: the host gives the data (``reconcile(VolumeProjection)``); the colour map,
Log and levels are this view's own state, since a 3D Viewer's presentation is nothing a page persists, so the view
draws itself again when they change. A volume above the 3D Viewer's limit is refused with the reason and a
"Show the 2× view" button (``downsample_volume_2x``). Where OpenGL is not available (an offscreen display) no GL
widget is built: the view says so and still computes ``rgba``, so the pipeline is testable everywhere.

Three shared RangeRows select displayed bin centres along the projection's labeled axes. Blank bounds use
the full axis; a crop shares the existing volume buffer and changes neither the scientific result nor its grid.
Each new result resets these presentation ranges, and closing the view releases their selected buffer.

Three axis arrows (the maintainer, 2026-11-21: "arrows showing the 3 axes directions. Like a standard 3 arrow
thing"): red, green and blue, one per axis in the projection's order, from the box corner where every axis is at its
lowest coordinate along the box's edges toward increasing coordinate and past the box, each tip labeled with its axis
and range (``axis_arrows``, pure geometry).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from xdart.gui.pages.operation_owner import OperationCancelled, OperationTerminalStatus
from xdart.gui.pages.values import PageCleanup
from xdart.gui.widgets.controls_panel import RangeRow, SectionCard
from xdart.gui.widgets.intensity_controls import IntensityControls
from xdart.gui.widgets.latest_request import LatestRequestOwner
from xrd_tools.rsm.volume_render import (
    MAX_RENDER_VOXELS, VolumeRenderRefused, check_render_size, color_table, colour_volume, downsample_volume_2x,
    log_transform, volume_index, volume_levels,
)

from .shell_widgets import TitleLabel, color_map_combo, log_toggle, set_combo_value

_GL_AVAILABLE: bool | None = None


def opengl_available() -> bool:
    """Whether this display gives an OpenGL context (an offscreen display does not); probed once."""
    global _GL_AVAILABLE
    if _GL_AVAILABLE is None:
        try:
            _GL_AVAILABLE = bool(QtGui.QOpenGLContext().create())
        except Exception:  # no GL module or platform plugin: no 3-D drawing, the view says so
            _GL_AVAILABLE = False
    return _GL_AVAILABLE


@dataclass(frozen=True)
class VolumeProjection:
    """One volume for ``VolumeView``: ``values`` (shared, not copied) on its three bin-centre ``axes``, with the
    axes' labels and a title."""

    values: np.ndarray
    axes: tuple[np.ndarray, np.ndarray, np.ndarray]
    labels: tuple[str, str, str]
    title: str = ""

    def __post_init__(self) -> None:
        if type(self.values) is not np.ndarray or self.values.ndim != 3:
            raise TypeError("a volume projection holds one 3-D volume")
        if (len(self.axes) != 3 or len(self.labels) != 3
                or tuple(np.shape(axis) for axis in self.axes) != tuple((n,) for n in self.values.shape)):
            raise TypeError("a volume projection's three axes hold one centre per voxel")


@dataclass(frozen=True, eq=False)
class _DrawRequest:
    """One draw asked for: the volume drawn (shared, not copied) and its axes, Log, the levels (``automatic``:
    Int's percentiles of this draw; else the typed ``levels``), ``reset`` (the intensity controls go back to
    automatic) and the colour table. With ``index`` and ``alpha`` (a colour-map change), only the table is applied
    to that index, coloured at ``levels``."""

    values: np.ndarray
    axes: tuple
    log: bool
    automatic: bool
    reset: bool
    levels: tuple[float, float] | None
    color_map: str
    table: np.ndarray
    index: np.ndarray | None = None
    alpha: np.ndarray | None = None
    percentiles: tuple[float, float] | None = None

    def matches(self, other) -> bool:
        """The same draw: the same volume, index and settings."""
        return (other is not None and other.values is self.values and other.index is self.index
                and (other.log, other.automatic, other.reset, other.levels, other.color_map, other.percentiles)
                == (self.log, self.automatic, self.reset, self.levels, self.color_map, self.percentiles))


@dataclass(eq=False)
class _Drawn:
    """A draw's result: the RGBA, the index and opacity it was coloured from at ``levels``, and (a full draw) the
    domain and automatic levels the intensity controls take."""

    rgba: np.ndarray
    index: np.ndarray
    alpha: np.ndarray
    levels: tuple[float, float]
    domain: tuple[float, float] | None = None
    auto: tuple[float, float] | None = None


#: the axis arrows' colours, in the projection's axis order: the usual x, y, z red, green and blue
ARROW_COLOURS = ((0.90, 0.22, 0.20, 1.0), (0.25, 0.75, 0.30, 1.0), (0.25, 0.50, 0.95, 1.0))


@dataclass(frozen=True)
class AxisArrow:
    """One axis arrow of the 3D Viewer, in voxel coordinates: from ``start`` to ``tip`` along ``direction`` (a unit
    vector along one box edge), the head a cone ``head_length`` long and ``head_radius`` wide at ``tip``, and the
    ``label`` written at ``label_at``, just past the tip so the head does not cover it."""

    start: tuple[float, float, float]
    tip: tuple[float, float, float]
    direction: tuple[float, float, float]
    head_length: float
    head_radius: float
    label: str
    label_at: tuple[float, float, float]


def axis_arrows(shape, axes, labels) -> tuple[AxisArrow, AxisArrow, AxisArrow]:
    """The 3D Viewer's three axis arrows for a volume of ``shape`` drawn in voxel coordinates on bin-centre ``axes``:
    each from the box corner where every axis is at its lowest coordinate, along the box's edge toward its increasing
    coordinate and past the box by an eighth of its longest side, labeled with its axis and the range it spans."""
    sizes = tuple(float(size) for size in shape)
    longest = max(sizes)
    rising = tuple(bool(float(axis[-1]) >= float(axis[0])) for axis in axes)
    corner = tuple(0.0 if up else size for up, size in zip(rising, sizes, strict=True))
    head = 0.06 * longest
    arrows = []
    for index, (label, axis, up, size) in enumerate(zip(labels, axes, rising, sizes, strict=True)):
        direction = tuple((1.0 if up else -1.0) if part == index else 0.0 for part in range(3))
        reach = size + longest / 8.0
        tip = tuple(corner[part] + direction[part] * reach for part in range(3))
        low, high = sorted((float(axis[0]), float(axis[-1])))
        label_at = tuple(tip[part] + direction[part] * 2.0 * head for part in range(3))
        arrows.append(AxisArrow(corner, tip, direction, head, head / 2.5, f"{label} {low:.4g}…{high:.4g}", label_at))
    return tuple(arrows)


def arrow_head(arrow: AxisArrow, sides: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """The cone at ``arrow``'s tip: its vertices (the apex, the base centre, then the base circle) and triangles."""
    direction = np.asarray(arrow.direction, dtype=np.float64)
    axis = int(np.flatnonzero(direction)[0])
    across = [part for part in range(3) if part != axis]
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    base = np.asarray(arrow.tip) - direction * arrow.head_length
    vertexes = np.empty((sides + 2, 3), dtype=np.float32)
    vertexes[0], vertexes[1] = arrow.tip, base
    ring = np.repeat(base[None, :], sides, axis=0)
    ring[:, across[0]] += arrow.head_radius * np.cos(angles)
    ring[:, across[1]] += arrow.head_radius * np.sin(angles)
    vertexes[2:] = ring
    following = 2 + (np.arange(sides) + 1) % sides
    around = 2 + np.arange(sides)
    faces = np.concatenate([np.stack([np.zeros(sides, int), around, following], axis=1),
                            np.stack([np.ones(sides, int), following, around], axis=1)]).astype(np.uint32)
    return vertexes, faces


def _draw_volume(request: _DrawRequest, cancel, _progress):
    """A draw on the view's worker: the RGBA of ``request`` (``volume_rgba``'s bytes), or the refusal the view
    shows. Cancelled between its steps when a later draw supersedes it."""
    def check():
        if cancel.is_set():
            raise OperationCancelled()

    if request.index is not None:  # a colour-map change: the new table on the index kept
        return _Drawn(colour_volume(request.table, request.index, request.alpha), request.index, request.alpha,
                      request.levels)
    shown = log_transform(request.values) if request.log else request.values
    check()
    finite = np.isfinite(shown)
    if not finite.any():
        return VolumeRenderRefused("VOLUME_EMPTY", "The volume holds no finite value to draw.")
    domain = (float(np.min(shown, where=finite, initial=np.inf)),
              float(np.max(shown, where=finite, initial=-np.inf)))
    del finite
    check()
    auto = volume_levels(shown, log=request.log, percentiles=request.percentiles)
    levels = auto if request.automatic or request.percentiles is not None else request.levels
    try:
        index, alpha = volume_index(shown, levels)
    except VolumeRenderRefused as refused:
        return refused
    del shown  # the Log copy goes before the RGBA is made
    check()
    return _Drawn(colour_volume(request.table, index, alpha), index, alpha, tuple(float(v) for v in levels), domain,
                  auto)


class VolumeView(QtWidgets.QFrame):
    """The 3D Viewer: a volume in a labelled box under Int's colour map, Log and intensity controls."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("volumeView")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        bar = QtWidgets.QHBoxLayout()
        self.title = TitleLabel("")  # shortened when the bar is narrower, the whole title in its tooltip
        self.color_map = color_map_combo()
        self.log_scale = log_toggle()
        self.intensity = IntensityControls(self, percentiles=(0.5, 99.5))
        bar.addWidget(self.title, 1)
        bar.addWidget(self.intensity)
        bar.addWidget(self.color_map)
        bar.addWidget(self.log_scale)
        layout.addLayout(bar)
        self.range_card = SectionCard("Display ranges", collapsible=True)
        self.range_card.setToolTip("Crop the displayed volume by coordinate; the scientific result is unchanged.")
        self.axis_ranges = []
        self._range_settings = {}
        for index, label in enumerate(("H", "K", "L")):
            row = RangeRow(
                label=label,
                low={"path": ("volume_range", str(index), "low"), "value": "", "placeholder": "Auto"},
                high={"path": ("volume_range", str(index), "high"), "value": "", "placeholder": "Auto"})
            for widget in (row, row.label, row._low, row._high):
                widget.setToolTip(
                    "Minimum and maximum displayed coordinates only. Blank bounds use the full axis; "
                    "the scientific result is unchanged. Available when a volume is shown.")
            row.valueChanged.connect(self._range_edited)
            self.range_card.add_row(row)
            self.axis_ranges.append(row)
        self.range_card.setEnabled(False)
        layout.addWidget(self.range_card)
        self.notice = QtWidgets.QLabel("")
        self.notice.setObjectName("volumeViewNotice")
        self.notice.setWordWrap(True)
        self.notice.setVisible(False)
        layout.addWidget(self.notice)
        self.half_view = QtWidgets.QPushButton("Show the 2× view")
        self.half_view.setObjectName("volumeViewHalf")
        self.half_view.setVisible(False)
        self.half_view.clicked.connect(self.show_half_view)
        layout.addWidget(self.half_view, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
        self.gl = self._volume = self._box = None
        self._axis_items: list = []
        if opengl_available():
            import pyqtgraph.opengl as gl  # lazy: an offscreen display never loads the GL items
            self.gl = gl.GLViewWidget()
            self.gl.setObjectName("volumeGLView")
            layout.addWidget(self.gl, 1)
        else:
            unavailable = QtWidgets.QLabel("3-D drawing needs OpenGL, which this display does not provide.")
            unavailable.setObjectName("volumeViewNoOpenGL")
            unavailable.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(unavailable, 1)
        #: the RGBA volume drawn now (uint8, the drawn volume's shape + (4,)), or None
        self.rgba: np.ndarray | None = None
        #: the 3D Viewer's limit (``volume_render.MAX_RENDER_VOXELS``: 256³, 64 MiB of RGBA)
        self.max_voxels = MAX_RENDER_VOXELS
        self._projection: VolumeProjection | None = None
        self._display = None
        self._crop_key = None
        self._range_refusal = False
        self._half = None  # the 2× view of the projection, once asked for
        # the drawn image's index and opacity (2 B a voxel), what they were made from and at, and its colour map: a
        # colour-map change applies another table to them
        self._index = self._alpha = self._index_values = self._index_log = None
        self._index_levels = self._index_auto = self._index_domain = self._drawn_map = None
        self._index_percentiles = None
        # the draws, on the shared latest-request owner (the job bound late, so a test can hold its result); a draw
        # that would show the image shown is one whose index is the kept one, under the drawn colour map
        self._requests = LatestRequestOwner(
            lambda request, cancel, progress: _draw_volume(request, cancel, progress), self._done,
            same=lambda request, other: request.matches(other),
            unchanged=lambda request, _shown: (request.index is not None and request.index is self._index
                                               and request.color_map == self._drawn_map),
            parent=self)
        self.color_map.currentTextChanged.connect(lambda _name: self._draw())
        self.log_scale.toggled.connect(lambda _checked: self._draw(reset_levels=True))
        self.intensity.rangeChanged.connect(lambda _low, _high: self._draw())
        self.intensity.autoToggled.connect(lambda _checked: self._draw())

    @property
    def projection(self) -> VolumeProjection | None:
        return self._projection

    @property
    def drawn_shape(self) -> tuple[int, int, int] | None:
        """The shape drawn now: the volume's, or its 2× view's."""
        return None if self.rgba is None else tuple(self.rgba.shape[:3])

    @property
    def computing(self) -> bool:
        """Whether a draw asked for is still being computed (the image shown is the one before it)."""
        return self._requests.computing

    @property
    def _wanted(self) -> _DrawRequest | None:
        """The draw asked for and not yet drawn (the shared owner's), or None."""
        return self._requests.wanted

    @property
    def _running(self):
        """``(identity, request)`` of the draw on the worker (the shared owner's), or None."""
        return self._requests.running

    def reconcile(self, projection: VolumeProjection, *, clear_previous_draw: bool = False,
                  preserve_controls: bool = False) -> None:
        """Show ``projection`` at full resolution. A comparison can clear the old draw while the new one computes,
        and can keep display ranges and intensity settings when the axes still describe the same grid."""
        if type(projection) is not VolumeProjection:
            raise TypeError("a volume view draws a VolumeProjection")
        previous = self._projection
        keep_controls = (preserve_controls and previous is not None and previous.labels == projection.labels
                         and all(np.array_equal(old, new)
                                 for old, new in zip(previous.axes, projection.axes, strict=True)))
        if clear_previous_draw:
            self._clear_draw()
            self._display = None
        if not keep_controls:
            self._range_settings.clear()
        self._projection, self._half = projection, None
        self._crop_key = None
        self.range_card.setEnabled(True)
        for label, axis, row in zip(projection.labels, projection.axes, self.axis_ranges, strict=True):
            row.label.setText(label)
            tip = f"Displayed {label} coordinate range only. Blank bounds use the full axis; bin centres are selected."
            for widget in (row, row.label, row._low, row._high):
                widget.setToolTip(tip)
            for editor, bound in ((row._low, np.min(axis)), (row._high, np.max(axis))):
                if not keep_controls:
                    editor.setText("")
                editor.setPlaceholderText(f"Auto · {float(bound):.6g}")
        self.title.setText(projection.title)
        self.title.setToolTip(projection.title)
        self._apply_ranges(reset_levels=not keep_controls)

    def _range_edited(self, path, value) -> None:
        text = str(value).strip()
        if self._range_settings.get(tuple(path), "") == text:
            return
        self._range_settings[tuple(path)] = text
        self._apply_ranges()

    def _apply_ranges(self, *, reset_levels=False) -> None:
        """Select existing bin centres with array views; never read or regrid the source."""
        if self._projection is None:
            return
        slices = []
        try:
            for index, (axis, label) in enumerate(zip(self._projection.axes, self._projection.labels, strict=True)):
                bounds = []
                for side, default in (("low", np.min(axis)), ("high", np.max(axis))):
                    text = self._range_settings.get(("volume_range", str(index), side), "")
                    try:
                        value = float(text) if text else float(default)
                    except ValueError:
                        raise ValueError(f"{label} {side} needs a finite number") from None
                    if not np.isfinite(value):
                        raise ValueError(f"{label} {side} needs a finite number")
                    bounds.append(value)
                if bounds[0] > bounds[1]:
                    raise ValueError(f"{label} minimum must not exceed maximum")
                selected = np.flatnonzero((axis >= bounds[0]) & (axis <= bounds[1]))
                if not selected.size:
                    raise ValueError(f"{label} range contains no bin centres")
                slices.append(slice(int(selected[0]), int(selected[-1]) + 1))
        except ValueError as error:
            self._range_refusal = True
            self._ask(None)  # an earlier draw cannot clear this refusal when it returns
            self._show_notice(str(error), offer_half=False)
            return
        self._range_refusal = False
        key = tuple((selection.start, selection.stop) for selection in slices)
        if key == self._crop_key:
            self._show_notice("", offer_half=False)
            self._draw()
            return
        self._crop_key = key
        full = all(selection.start == 0 and selection.stop == size
                   for selection, size in zip(slices, self._projection.values.shape, strict=True))
        self._display = (self._projection.values if full else self._projection.values[tuple(slices)],
                         tuple(axis[selection] for axis, selection in zip(self._projection.axes, slices, strict=True)))
        self._half = None
        self._draw(reset_levels=reset_levels)

    def show_half_view(self) -> None:
        """Draw the 2× view (2×2×2 block means) of a volume above the 3D Viewer's limit."""
        if self._projection is None:
            return
        values, axes = self._display
        self._half = downsample_volume_2x(axes, values)
        self._draw(reset_levels=True)

    def set_color_map(self, name: str) -> None:
        set_combo_value(self.color_map, name, fallback="Default")

    def release(self) -> None:
        """Let go of the volume, its RGBA and its index (the window closing); a draw still computing is dropped,
        and its buffers freed, when it returns."""
        self._requests.release()
        self._projection = self._half = None
        self._display = self._crop_key = None
        self._range_refusal = False
        self._range_settings.clear()
        self.range_card.setEnabled(False)
        self.title.setText("")
        self.title.setToolTip("")
        self._clear_draw()
        self._show_notice("", offer_half=False)
        self.intensity.sync(None, None, reset=True)

    def clear(self, notice: str = "") -> None:
        """Show no volume, saying why (``notice``: a host's own, such as no fit shown or a volume being read), as
        ``release`` lets it go (RSM-FIT-WINDOWS-UI-1229 D: a comparison side with nothing to draw)."""
        self.release()
        self._show_notice(notice, offer_half=False)

    def shutdown(self):
        """Close the view's worker (its host closing), as the page's owners close: CLEAN, or PENDING while a draw
        still runs (the host asks again); nothing is drawn after it."""
        return self._requests.shutdown()

    def _drawn(self):
        if self._half is not None:
            return self._half.values, self._half.axes
        return self._display

    def _draw(self, *, reset_levels: bool = False) -> None:
        """Ask for a draw of the volume shown under the controls now (the size check here, the colouring on the
        worker): a new index for a new volume, Log or levels, the kept index under another colour map, nothing
        when the image shown is already this draw."""
        if self._projection is None or self._range_refusal:
            return
        values, axes = self._drawn()
        try:
            check_render_size(values.shape, self.max_voxels)
        except VolumeRenderRefused as refused:
            self._ask(None)
            self._clear_draw()
            self._show_notice(str(refused), offer_half=self._half is None)
            return
        wanted = self._requests.wanted
        if wanted is not None and wanted.reset:
            reset_levels = True  # a reset not yet drawn (Log's) holds for the draw that supersedes it
        log = self.log_scale.isChecked()
        self.intensity.set_percentile_defaults((0.1, 99.9) if log else (0.5, 99.5))
        automatic = reset_levels or self.intensity.autoscale.isChecked()
        percentiles = self.intensity.percentile_values()
        if percentiles is not None and reset_levels:
            percentiles = (0.1, 99.9) if log else (0.5, 99.5)
        levels = None if automatic or percentiles is not None else tuple(float(v) for v in self.intensity.values())
        kept = (self._index is not None and self._index_values is values and self._index_log == log
                and self._index_percentiles == percentiles
                and (percentiles is not None or self._index_levels == (self._index_auto if automatic else levels)))
        if kept and reset_levels:
            # Log on and off can return to the image already drawn. Reset the controls even if the
            # latest-request owner skips that unchanged image or only recolours its cached index.
            blocker = QtCore.QSignalBlocker(self.intensity)
            self.intensity.sync(self._index_domain, self._index_auto, reset=True)
            del blocker
        name = self.color_map.currentText()
        try:
            table = color_table(name)
        except VolumeRenderRefused as refused:  # a colour map matplotlib lacks: refused as volume_rgba refused it
            self._apply(None, refused)
            self._ask(None)
            return
        index = (self._index, self._alpha) if kept else (None, None)
        self._ask(_DrawRequest(values, axes, log, automatic, reset_levels,
                               self._index_levels if kept else levels, name, table, *index, percentiles))

    def _ask(self, request: _DrawRequest | None) -> None:
        """Ask the shared owner for ``request`` (None: none; the latest wins), the notice saying a draw is on its
        way while the image shown stays."""
        if self._requests.ask(request):
            self._show_notice(_DRAWING, offer_half=False)
        elif self.notice.text() == _DRAWING:
            self._show_notice("", offer_half=False)

    def _done(self, request: _DrawRequest, terminal) -> bool:
        """The draw asked for returned (the shared owner's ``done``): drawn, or its refusal or failure named;
        whether it is drawn."""
        if terminal.status is OperationTerminalStatus.RETURNED:
            return self._apply(request, terminal.payload)
        return self._apply(request, VolumeRenderRefused(
            "VOLUME_DRAW_FAILED", f"the 3D view could not be drawn ({terminal.failure_type}: "
                                  f"{terminal.failure_message})"))

    def _apply(self, request: _DrawRequest, drawn) -> bool:
        """Show a draw (the GUI thread's part: the intensity controls, then the GL upload) or its refusal; whether
        it is drawn."""
        if isinstance(drawn, VolumeRenderRefused):
            self._clear_draw()
            self._show_notice(str(drawn), offer_half=False)
            return False
        if drawn.domain is not None:  # a full draw: the controls take its domain and automatic levels
            domain = drawn.domain
            blocker = QtCore.QSignalBlocker(self.intensity)
            self._index_domain = domain if domain[1] > domain[0] else (domain[0], domain[0] + 1.0)
            self.intensity.sync(self._index_domain, drawn.levels, reset=request.reset)
            del blocker
            self._index_auto = drawn.auto
        self.rgba = drawn.rgba
        self._index, self._alpha, self._index_levels = drawn.index, drawn.alpha, drawn.levels
        self._index_values, self._index_log, self._drawn_map = request.values, request.log, request.color_map
        self._index_percentiles = request.percentiles
        self._show_notice("", offer_half=False)
        self._draw_items(request.axes)
        return True

    def _clear_draw(self) -> None:
        self.rgba = None
        self._forget_index()
        self._clear_items()

    def _forget_index(self) -> None:
        self._requests.forget()  # no image shown: no draw is the image shown
        self._index = self._alpha = self._index_values = self._index_log = None
        self._index_levels = self._index_auto = self._index_domain = self._drawn_map = None
        self._index_percentiles = None

    def _show_notice(self, text: str, *, offer_half: bool) -> None:
        self.notice.setText(text)
        self.notice.setVisible(bool(text))
        self.half_view.setVisible(offer_half)

    def _clear_items(self, *, keep_volume=False) -> None:
        if self.gl is None:
            return
        for item in (self._box, *self._axis_items):
            if item is not None:
                self.gl.removeItem(item)
        if self._volume is not None and not keep_volume:
            self._delete_volume_texture()
            self.gl.removeItem(self._volume)
            self._volume.setData(None)
            self._volume = None
        self._box = None
        self._axis_items = []
        self.gl.setToolTip("")

    def _delete_volume_texture(self) -> None:
        """Release pyqtgraph's raw texture while its owning OpenGL context can still use it."""
        texture = self._volume.texture
        if texture is None:
            return  # the item has never uploaded
        context = self.gl.context()
        if context is None or not context.isValid():
            return
        from OpenGL import GL

        previous = QtGui.QOpenGLContext.currentContext()
        surface = None if previous is None else previous.surface()
        if previous is not context:
            self.gl.makeCurrent()
        try:
            if QtGui.QOpenGLContext.currentContext() is context:
                GL.glDeleteTextures([texture])
                self._volume.texture = None
        finally:
            if previous is not context and QtGui.QOpenGLContext.currentContext() is context:
                self.gl.doneCurrent()
                if previous is not None and surface is not None:
                    previous.makeCurrent(surface)

    def _draw_items(self, axes) -> None:
        if self.gl is None:
            return
        import pyqtgraph.opengl as gl
        self._clear_items(keep_volume=True)
        nx, ny, nz = self.rgba.shape[:3]
        if self._volume is None:
            self._volume = gl.GLVolumeItem(self.rgba, sliceDensity=1, smooth=True, glOptions="translucent")
            self.gl.addItem(self._volume)
        else:
            self._volume.setData(self.rgba)
        self._box = gl.GLBoxItem(size=QtGui.QVector3D(nx, ny, nz))
        labels = self._projection.labels
        for arrow, colour in zip(axis_arrows((nx, ny, nz), axes, labels), ARROW_COLOURS, strict=True):
            vertexes, faces = arrow_head(arrow)
            shaft = gl.GLLinePlotItem(pos=np.array([arrow.start, vertexes[1]], dtype=np.float32), color=colour,
                                      width=2.0, antialias=True, glOptions="opaque")
            head = gl.GLMeshItem(vertexes=vertexes, faces=faces, color=colour, smooth=False, drawEdges=False,
                                 glOptions="opaque")
            for item in (shaft, head):  # drawn before the translucent volume, so they show through it
                item.setDepthValue(-1)
            text = gl.GLTextItem(pos=arrow.label_at, text=arrow.label,
                                 color=QtGui.QColor.fromRgbF(*colour))
            self._axis_items.extend((shaft, head, text))
        self.gl.setToolTip(
            "Drag to turn the volume, scroll to zoom. The red, green and blue arrows point along increasing "
            f"{labels[0]}, {labels[1]} and {labels[2]}, each labeled with the range drawn.")
        for item in (self._box, *self._axis_items):
            self.gl.addItem(item)
        self.gl.opts["center"] = QtGui.QVector3D(nx / 2.0, ny / 2.0, nz / 2.0)
        # GLViewWidget uses a fixed horizontal field of view. Wider viewports
        # need more distance to leave room above the volume for the labels.
        aspect = self.gl.width() / max(1, self.gl.height())
        self.gl.setCameraPosition(distance=2.8 * max(nx, ny, nz) * max(1.0, aspect / 1.55))


class VolumeComparison(QtWidgets.QSplitter):
    """A data volume and a fitted model on two ``VolumeView``s: the 3D Viewer window's comparison, side by side
    (RSM-FIT-WINDOWS-UI-1229 D2, his pick "Data and fit side by side"), and a 3-D region fit's own 3-D view, one above
    the other (RSM-RANGES-FROM-VIEW-1229, his pick "3-D view inside"; side by side they need about 1,620 px beside the
    window's options). ``show_comparison`` draws each side or shows its notice; the full ``source`` key decides whether
    a side redrawn keeps its controls."""

    def __init__(self, orientation=QtCore.Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.setObjectName("volumeComparison")
        self.setChildrenCollapsible(False)
        self.view, self.fit_view = VolumeView(), VolumeView()
        #: the data's view, then the model's
        self.views = (self.view, self.fit_view)
        for view in self.views:
            self.addWidget(view)
        self._source = None

    def show_comparison(self, data, fit, *, source) -> None:
        """Draw each side (a ``VolumeProjection``) or show its notice (text). The full ``source`` key governs control
        retention."""
        same_source = source == self._source
        for view, side in zip(self.views, (data, fit), strict=True):
            if isinstance(side, str):
                if view.projection is not None or view.notice.text() != side:
                    view.clear(side)
            elif side is not view.projection or not same_source:
                view.reconcile(side, clear_previous_draw=True, preserve_controls=same_source)
        self._source = source

    @property
    def computing(self) -> bool:
        """Whether a draw asked for is still being computed in a view (``VolumeView.computing``)."""
        return any(view.computing for view in self.views)

    def release(self) -> None:
        """Both views let their volumes go (``VolumeView.release``)."""
        for view in self.views:
            view.release()
        self._source = None

    def shutdown(self):
        """The views' workers closed with the host (``VolumeView.shutdown``), every view asked on each visit, so a busy
        draw in one never holds up the other's: the first not CLEAN, else CLEAN."""
        receipts = [view.shutdown() for view in self.views]
        return next((receipt for receipt in receipts if receipt.status is not PageCleanup.CLEAN), receipts[0])


_DRAWING = "Drawing the 3D view…"

__all__ = ["ARROW_COLOURS", "AxisArrow", "VolumeComparison", "VolumeProjection", "VolumeView", "arrow_head",
           "axis_arrows", "opengl_available"]
