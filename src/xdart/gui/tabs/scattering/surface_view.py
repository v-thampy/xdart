"""A 2-D map as an interactive surface: the region fit windows' "Surface" (RSM-FIT-WINDOWS-UI-1229 S).

The maintainer, 2026-12-05: "something like a surf plot in matlab might be useful … a button to toggle between a heatmap
kind of plot like we have now and a surf plot?", his pick "Toggle, in this lane (Recommended)", and "Even better if we
can have an interactive surf plot where we can rotate it around in addition to the regular zooming and panning". A
capability no owner had, so a new shared component beside the 3D Viewer's ``volume_view`` (hard rule 14), on the same
OpenGL path: pyqtgraph's ``GLSurfacePlotItem`` in its own ``GLViewWidget``, whose mouse turns, zooms and pans it.

The data is the surface, in a unit box: x and y are its axes' coordinates scaled to 0–1, and z is its value scaled
between the finite minimum and maximum of the data and the model together, so the model's wire mesh (edges only, at most
60 lines each way) sits on the surface's heights. Log is the 3D Viewer's (``volume_render.log_transform``, one shift for
both, as it takes them stacked). The colours are its colour table between its levels (``volume_levels``,
``volume_index``), opaque where the data is finite. A sample without data sits on the floor, transparent, and no
triangle touches it: the surface draws its own triangles (``SurfaceMesh.faces``), since pyqtgraph's would cover the
whole grid and bridge the holes. The wire breaks where the model has no value, and a model with no finite value (no fit
yet) draws none. It is drawn light, 2 px wide, a hundredth of the box above the model's heights (``drawn_wire``), so it
shows on the map's dark floor and where the model meets the data (RSM-RANGES-FROM-VIEW-1229). Three axis arrows, the 3D
Viewer's (``axis_arrows``), name x, y and the intensity with the ranges the box spans.

Contract, as ``VolumeView``'s: the host gives the data (``reconcile(SurfaceProjection)``), here with the colour map and
Log its top bar sets (``ScientificView``'s keyed surface panel). There is no worker: at most a region fit's 100,000
points, made vectorised on the GUI thread. Where OpenGL is not available (an offscreen display) no GL widget is built;
the view says so and still makes its mesh (``surface_mesh``, module-level and pure, like ``axis_arrows``), so it is
testable everywhere. The camera (where it looks from, its distance and its field of view) is kept across redraws, and
``reset_camera`` sets it back (when the surface is switched on).
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from xrd_tools.rsm.volume_render import VolumeRenderRefused, color_table, log_transform, volume_index, volume_levels

from .shell_values import AxisProjection
from .volume_view import ARROW_COLOURS, arrow_head, axis_arrows, opengl_available

#: the wire mesh's most lines each way
MAX_WIRE_LINES = 60
#: the model's wire as drawn: near white and 2 px, a hundredth of the box's height above the model's heights, so it
#: shows on the map's dark floor and where the model meets the data (RSM-RANGES-FROM-VIEW-1229, his pick "Surface
#: wire": "a light, slightly thicker wire just above the surface"; near black, it vanished on the dark colours)
WIRE_COLOUR = (0.97, 0.97, 0.97, 1.0)
WIRE_WIDTH = 2.0
WIRE_LIFT = 0.01
_PAN = "⌘-drag" if sys.platform == "darwin" else "Ctrl+drag"
#: how to turn the surface with the mouse (GLViewWidget's own controls)
MOUSE_TIP = (f"Left-drag to rotate the surface, the mouse wheel to zoom, {_PAN} or middle-drag to pan. The surface is "
             "the data, coloured as the 3D Viewer colours it; the light wire is the fitted model, drawn just above its "
             "heights; a point without data sits on the floor, transparent.")
_NO_FINITE = "No surface: this map has no finite value."


@dataclass(frozen=True, eq=False)
class SurfaceProjection:
    """A 2-D map to draw as a surface: ``data`` (y, x) on its two axes, as a keyed image panel's image; ``mesh``, a
    second map on the same grid drawn as a wire mesh (a fit's model), or None; the colour map, Log and a title."""

    data: np.ndarray
    x_axis: AxisProjection
    y_axis: AxisProjection
    mesh: np.ndarray | None = None
    color_map: str = "Default"
    log_scale: bool = False
    title: str = ""

    def __post_init__(self) -> None:
        if type(self.x_axis) is not AxisProjection or type(self.y_axis) is not AxisProjection:
            raise TypeError("a surface's axes are AxisProjections")
        shape = (self.y_axis.values.size, self.x_axis.values.size)
        if type(self.data) is not np.ndarray or self.data.shape != shape:
            raise TypeError("a surface's data is (y, x) on its two axes")
        if self.mesh is not None and (type(self.mesh) is not np.ndarray or self.mesh.shape != shape):
            raise TypeError("a surface's mesh is a map on its data's grid")
        if type(self.color_map) is not str or type(self.title) is not str or type(self.log_scale) is not bool:
            raise TypeError("a surface's colour map and title are text, its Log a bool")


@dataclass(frozen=True, eq=False)
class SurfaceMesh:
    """A surface ready to draw, in the unit box and in ``GLSurfacePlotItem``'s order: ``x`` (nx,) and ``y`` (ny,), the
    axes scaled to 0–1; ``z`` (nx, ny), the heights, 0 where the data has no value; ``colors`` (nx, ny, 4), RGBA in 0–1,
    transparent where the data has no value; ``wire``, the model's polylines along x (one per kept row of the map,
    (r, nx, 3)) and along y ((c, ny, 3)), r and c at most ``MAX_WIRE_LINES``, a height NaN where the model has no value,
    or None without a finite model; ``levels``, the colour levels in what is drawn (log10 with Log); ``faces`` (m, 3), the
    triangles drawn, as indices into the (nx, ny) grid flattened in C order, none with a vertex that has no data; and
    ``heights``, the values that z = 0 and z = 1 stand for, in what is drawn."""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    colors: np.ndarray
    wire: tuple[np.ndarray, np.ndarray] | None
    levels: tuple[float, float]
    faces: np.ndarray
    heights: tuple[float, float]


def _unit(values: np.ndarray) -> np.ndarray:
    """An axis's coordinates scaled to 0–1 (increasing coordinate, increasing position); a one-value axis at 0."""
    values = np.asarray(values, dtype=np.float64)
    low, high = float(np.min(values)), float(np.max(values))
    return (values - low) / (high - low) if high > low else np.zeros(values.shape)


def _kept_lines(count: int) -> np.ndarray:
    """At most ``MAX_WIRE_LINES`` of ``count`` grid lines, evenly spread, the first and the last among them."""
    return np.unique(np.rint(np.linspace(0, count - 1, min(count, MAX_WIRE_LINES))).astype(np.intp))


def _faces(finite: np.ndarray) -> np.ndarray:
    """The triangles of an (nx, ny) grid whose three vertices all hold data, as ``GLSurfacePlotItem`` splits each cell
    (its ``generateFaces``), as uint32 indices into the grid flattened in C order."""
    nx, ny = finite.shape
    if nx < 2 or ny < 2:
        return np.empty((0, 3), dtype=np.uint32)
    grid = np.arange(nx * ny, dtype=np.uint32).reshape(nx, ny)
    low_low, low_high, high_low, high_high = grid[:-1, :-1], grid[:-1, 1:], grid[1:, :-1], grid[1:, 1:]
    faces = np.concatenate((np.stack((low_low, low_high, high_low), axis=-1).reshape(-1, 3),
                            np.stack((high_low, low_high, high_high), axis=-1).reshape(-1, 3)))
    return np.ascontiguousarray(faces[finite.reshape(-1)[faces].all(axis=1)])


def surface_mesh(projection: SurfaceProjection) -> SurfaceMesh:
    """``projection`` as a surface in the unit box (the module's), its model as the wire. A map with no finite value is
    refused (``VolumeRenderRefused`` VOLUME_EMPTY), as is an unknown colour map (``color_table``'s)."""
    if type(projection) is not SurfaceProjection:
        raise TypeError("a surface mesh is made from a SurfaceProjection")
    data = np.asarray(projection.data, dtype=np.float64)
    model = None if projection.mesh is None else np.asarray(projection.mesh, dtype=np.float64)
    if model is not None and not np.isfinite(model).any():
        model = None  # no fit yet, or a result changed: no wire
    if not projection.log_scale:
        shown, shown_model = data, model
    elif model is None:
        shown, shown_model = log_transform(data), None
    else:  # one shift for both, so the wire sits on the surface's scale
        shown, shown_model = log_transform(np.stack((data, model)))
    finite = np.isfinite(shown)
    if not finite.any():
        raise VolumeRenderRefused("VOLUME_EMPTY", "the map has no finite value to show")
    table = color_table(projection.color_map)
    levels = volume_levels(shown, log=projection.log_scale)
    index, _alpha = volume_index(shown, levels)  # the 3D Viewer's colours; opaque wherever there is data
    low, high = float(np.min(shown[finite])), float(np.max(shown[finite]))
    if shown_model is not None:
        modelled = shown_model[np.isfinite(shown_model)]
        low, high = min(low, float(np.min(modelled))), max(high, float(np.max(modelled)))
    span = high - low if high > low else 1.0
    heights = np.zeros(shown.shape)
    np.divide(np.subtract(shown, low, dtype=np.float64), span, out=heights, where=finite)
    colors = np.empty(shown.shape + (4,), dtype=np.float32)
    colors[..., :3] = table[index, :3] / np.float32(255.0)
    colors[..., 3] = finite
    x, y = _unit(projection.x_axis.values), _unit(projection.y_axis.values)
    wire = None
    if shown_model is not None:
        model_heights = (np.asarray(shown_model, dtype=np.float64) - low) / span  # NaN where the model has no value
        rows, columns = _kept_lines(y.size), _kept_lines(x.size)
        along_x = np.empty((rows.size, x.size, 3))
        along_x[..., 0], along_x[..., 1], along_x[..., 2] = x[None, :], y[rows][:, None], model_heights[rows, :]
        along_y = np.empty((columns.size, y.size, 3))
        along_y[..., 0], along_y[..., 1], along_y[..., 2] = x[columns][:, None], y[None, :], model_heights[:, columns].T
        wire = (along_x, along_y)
    return SurfaceMesh(x, y, np.ascontiguousarray(np.clip(heights, 0.0, 1.0).T, dtype=np.float32),
                       np.ascontiguousarray(colors.transpose(1, 0, 2)), wire, (float(levels[0]), float(levels[1])),
                       _faces(np.ascontiguousarray(finite.T)), (low, high))


def wire_segments(wire) -> np.ndarray:
    """``SurfaceMesh.wire`` as line segments for a ``GLLinePlotItem`` in its "lines" mode: each pair of points one
    segment between neighbours along a polyline, none touching a point with no height (the wire breaks there)."""
    if wire is None:
        return np.empty((0, 3), dtype=np.float32)
    pieces = []
    for lines in wire:
        start, stop = lines[:, :-1, :], lines[:, 1:, :]
        drawn = np.isfinite(start[..., 2]) & np.isfinite(stop[..., 2])
        pieces.append(np.stack((start[drawn], stop[drawn]), axis=1).reshape(-1, 3))
    return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)


@dataclass(frozen=True, eq=False)
class DrawnWire:
    """The model's wire as the GL view draws it: its segments (``wire_segments``, ``WIRE_LIFT`` above the model's
    heights), ``WIRE_COLOUR`` and ``WIRE_WIDTH``."""

    segments: np.ndarray
    colour: tuple[float, float, float, float]
    width: float


def drawn_wire(mesh: SurfaceMesh) -> DrawnWire | None:
    """``mesh``'s wire as drawn, or None when it has none (no model, or no segment with heights at both ends)."""
    segments = wire_segments(mesh.wire)
    if not segments.size:
        return None
    lifted = segments.copy()
    lifted[:, 2] += np.float32(WIRE_LIFT)
    return DrawnWire(lifted, WIRE_COLOUR, WIRE_WIDTH)


_SURFACE_ITEM = None


def _surface_item():
    """A ``GLSurfacePlotItem`` that draws the mesh's own triangles. Its class is made on first use, so the GL items load
    only where there is OpenGL. pyqtgraph calls ``generateFaces`` only when its grid is made, so a redraw on the same
    grid whose triangles changed (another mask) sets them itself."""
    global _SURFACE_ITEM
    if _SURFACE_ITEM is None:
        import pyqtgraph.opengl as gl

        class HoledSurface(gl.GLSurfacePlotItem):
            def __init__(self):
                self.drawn_faces = np.empty((0, 3), dtype=np.uint32)
                super().__init__(computeNormals=False, glOptions="opaque")

            def generateFaces(self):  # GLSurfacePlotItem's hook when it makes its grid: the mesh's triangles
                self._faces = self.drawn_faces

            def draw_mesh(self, mesh: SurfaceMesh) -> None:
                changed = (mesh.faces.shape != self.drawn_faces.shape
                           or not np.array_equal(mesh.faces, self.drawn_faces))
                self.drawn_faces = mesh.faces
                self.setData(x=mesh.x, y=mesh.y, z=mesh.z, colors=mesh.colors)
                if changed:
                    self.opts["meshdata"].setFaces(mesh.faces)
                    self.meshDataChanged()

        _SURFACE_ITEM = HoledSurface
    return _SURFACE_ITEM()


class SurfaceView(QtWidgets.QFrame):
    """A 2-D map as a surface the mouse turns, zooms and pans (the module's), coloured as the 3D Viewer colours."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("surfaceView")
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.notice = QtWidgets.QLabel("")
        self.notice.setObjectName("surfaceViewNotice")
        self.notice.setWordWrap(True)
        self.notice.setVisible(False)
        layout.addWidget(self.notice)
        self.gl = None
        if opengl_available():
            import pyqtgraph.opengl as gl  # lazy: an offscreen display never loads the GL items
            self.gl = gl.GLViewWidget()
            self.gl.setObjectName("surfaceGLView")
            self.gl.setToolTip(MOUSE_TIP)
            layout.addWidget(self.gl, 1)
        else:
            unavailable = QtWidgets.QLabel("3-D drawing needs OpenGL, which this display does not provide.")
            unavailable.setObjectName("surfaceViewNoOpenGL")
            unavailable.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(unavailable, 1)
        self.setToolTip(MOUSE_TIP)
        self._projection: SurfaceProjection | None = None
        #: the mesh drawn now, or None (nothing shown, or a map with no finite value)
        self.mesh: SurfaceMesh | None = None
        #: the model's wire as drawn (``drawn_wire``), also where there is no GL view; None without one
        self.wire_drawn: DrawnWire | None = None
        self._surface = self._wire = None
        self._frame: list = []  # the box and the axis arrows
        self._frame_key = None
        self.reset_camera()

    @property
    def projection(self) -> SurfaceProjection | None:
        """The map shown now, or None."""
        return self._projection

    def reconcile(self, projection: SurfaceProjection) -> None:
        """Draw ``projection``, keeping the camera; a map with no finite value draws nothing and says so."""
        if type(projection) is not SurfaceProjection:
            raise TypeError("a surface is drawn from a SurfaceProjection")
        self._projection = projection
        try:
            mesh = surface_mesh(projection)
        except VolumeRenderRefused as refused:
            self.mesh = self.wire_drawn = None
            self._clear_items()
            self._show_notice(_NO_FINITE if refused.code == "VOLUME_EMPTY" else f"No surface: {refused}")
            return
        self.mesh = mesh
        self.wire_drawn = drawn_wire(mesh)
        self._show_notice("")
        self._draw_items(projection, mesh)

    def release(self) -> None:
        """Show nothing, and let go of the map, its mesh and its GL items (the camera stays)."""
        self._projection = self.mesh = self.wire_drawn = None
        self._clear_items()
        self._show_notice("")

    def reset_camera(self) -> None:
        """Look at the unit box as the surface first appears: matlab's default 3-D view (azimuth −37.5° from −y,
        elevation 30°: pyqtgraph's azimuth −127.5°), from the front left, near the corner the axis arrows start from."""
        if self.gl is not None:
            self.gl.setCameraParams(center=QtGui.QVector3D(0.5, 0.5, 0.4), distance=3.0, fov=60.0, elevation=30.0,
                                    azimuth=-127.5)

    def _show_notice(self, text: str) -> None:
        self.notice.setText(text)
        self.notice.setVisible(bool(text))

    def _clear_items(self) -> None:
        if self.gl is None:
            return
        for item in (self._surface, self._wire, *self._frame):
            if item is not None:
                self.gl.removeItem(item)
        self._surface = self._wire = None
        self._frame, self._frame_key = [], None

    def _draw_items(self, projection: SurfaceProjection, mesh: SurfaceMesh) -> None:
        if self.gl is None:
            return
        import pyqtgraph.opengl as gl
        if self._surface is None:
            self._surface = _surface_item()
            self.gl.addItem(self._surface)
        self._surface.draw_mesh(mesh)
        self._surface.setVisible(bool(mesh.faces.size))  # no triangle to draw: nothing (an empty buffer is not sent)
        wire = self.wire_drawn
        if wire is not None:
            if self._wire is None:
                self._wire = gl.GLLinePlotItem(mode="lines", color=wire.colour, width=wire.width, antialias=True,
                                               glOptions="opaque")
                self.gl.addItem(self._wire)
            self._wire.setData(pos=wire.segments)
            self._wire.setVisible(True)
        elif self._wire is not None:
            self._wire.setVisible(False)
        x, y = projection.x_axis, projection.y_axis
        labels = (_axis_label(x), _axis_label(y), "Log intensity" if projection.log_scale else "Intensity")
        ranges = tuple(np.array(sorted((float(np.min(axis.values)), float(np.max(axis.values))))) for axis in (x, y))
        key = (labels, *(tuple(values) for values in ranges), mesh.heights)
        if key != self._frame_key:  # the box and arrows, made again only when what they say changes
            for item in self._frame:
                self.gl.removeItem(item)
            self._frame = [gl.GLBoxItem(size=QtGui.QVector3D(1.0, 1.0, 1.0))]
            for arrow, colour in zip(axis_arrows((1.0, 1.0, 1.0), (*ranges, np.array(mesh.heights)), labels),
                                     ARROW_COLOURS, strict=True):
                vertexes, faces = arrow_head(arrow)
                shaft = gl.GLLinePlotItem(pos=np.array([arrow.start, vertexes[1]], dtype=np.float32), color=colour,
                                          width=2.0, antialias=True, glOptions="opaque")
                head = gl.GLMeshItem(vertexes=vertexes, faces=faces, color=colour, smooth=False, drawEdges=False,
                                     glOptions="opaque")
                text = gl.GLTextItem(pos=arrow.label_at, text=arrow.label, color=QtGui.QColor.fromRgbF(*colour))
                self._frame.extend((shaft, head, text))
            for item in self._frame:
                self.gl.addItem(item)
            self._frame_key = key


def _axis_label(axis: AxisProjection) -> str:
    return f"{axis.label} ({axis.unit})" if axis.unit else axis.label


__all__ = ["DrawnWire", "MAX_WIRE_LINES", "MOUSE_TIP", "SurfaceMesh", "SurfaceProjection", "SurfaceView",
           "WIRE_COLOUR", "WIRE_LIFT", "WIRE_WIDTH", "drawn_wire", "surface_mesh", "wire_segments"]
