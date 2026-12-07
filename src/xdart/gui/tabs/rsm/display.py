"""The committed RSM's six products as Int's scientific view draws them (AUD-9 stage 2b G7).

The page builds a ``KeyedPanelsProjection`` from the headless ``RSMViewerModel`` snapshot, the projection
authority, and ``ScientificView.reconcile_keyed`` draws it: the model's 2×3 layout
(``rsm_viewer_layout``: mean maps over selected coordinate intervals by default, optional thin planes,
then the three finite-voxel mean projections) on Int's image panes and 1-D plots, under Int's top bar (colour map,
Log), with Int's intensity controls and Share Axis (each coordinate's axes named alike, so the view links H,
K and L, or Qx, Qy and Qz, across the panels). Each slice spans its bins' outer edges (``rsm_axis_bounds``),
so each pixel sits at its bin centre (Codex's stage-1 review F3). No widget is built here (hard rule 14).
"""
from __future__ import annotations

import numpy as np

from xdart.gui.tabs.scattering.shell_values import (
    AxisProjection, KeyedImageProjection, KeyedOverlayCurve, KeyedPanelsProjection, KeyedTraceProjection,
)
from xrd_tools.session.display_logic import PanelRole
from xrd_tools.session.rsm_viewer_model import rsm_axis_bounds, rsm_viewer_layout

#: each panel's (horizontal, vertical) axis indices, in the layout's order: the slices' pairs, then each
#: projection's axis. A slice's normal is the axis it leaves out.
_AXES = ((0, 1), (1, 2), (2, 0), (0, None), (1, None), (2, None))


def slice_normal(horizontal: int, vertical: int) -> int:
    """The axis a slice through ``horizontal`` and ``vertical`` is taken along."""
    return 3 - horizontal - vertical


def rsm_empty_projection(coordinate_frame) -> KeyedPanelsProjection:
    """The native six-panel layout before an RSM result is loaded, with no invented data."""
    layout = rsm_viewer_layout(coordinate_frame)
    labels, symbols = coordinate_frame.axis_labels, coordinate_frame.axis_symbols
    empty = np.array([], dtype=float)
    panels = []
    for key, (horizontal, vertical) in zip((key for row in layout for key in row), _AXES, strict=True):
        x_axis = AxisProjection(empty, labels[horizontal], "")
        if vertical is not None:
            panels.append(KeyedImageProjection(
                key, f"{symbols[horizontal]}{symbols[vertical]} slice", np.empty((0, 0)), x_axis,
                AxisProjection(empty, labels[vertical], ""), 0, (), navigation=False))
        else:
            panels.append(KeyedTraceProjection(
                key, "", x_axis, empty, "Mean I"))
    return KeyedPanelsProjection(layout, tuple(panels), title="RSM", status="Open or calculate an RSM result")


def rsm_panel_coordinates(coordinate_frame) -> dict:
    """Each keyed panel's coordinates in its view's axis order (0 H, 1 K, 2 L; or Qx, Qy, Qz): a slice's (horizontal,
    vertical), a projection's (its axis,). Follow view reads a panel's settled spans in this order."""
    keys = (key for row in rsm_viewer_layout(coordinate_frame) for key in row)
    return {key: tuple(axis for axis in axes if axis is not None) for key, axes in zip(keys, _AXES, strict=True)}


def rsm_slice_normals(values) -> dict[str, int]:
    """Each slice panel's instance, by the axis its index steps along (0 H, 1 K, 2 L; or Qx, Qy, Qz)."""
    keys = [key for row in rsm_viewer_layout(values.coordinate_frame) for key in row]
    return {key.instance: slice_normal(*axes) for key, axes in zip(keys, _AXES, strict=True)
            if key.role is PanelRole.SLICE_2D}


#: The plot modes RSM offers on its keyed row (RSM-STITCH-OVERLAY-1228; the maintainer's pick "Single and Overlay").
RSM_PLOT_MODES = ("Single", "Overlay")


def rsm_keyed_projection(values, snapshot, *, color_map: str = "Default", log_scale: bool = False,
                         title: str = "", background_enabled: bool = False,
                         background_set: bool = False, share_axis: bool = False,
                         plot_modes: tuple[str, ...] = (), plot_mode: str = "Single", overlays=(),
                         name: str = "") -> KeyedPanelsProjection:
    """The six products of ``snapshot`` (``values``' viewer-model snapshot) as a keyed layout, offering
    ``plot_modes`` (the page passes ``RSM_PLOT_MODES``; another host none) with ``plot_mode`` chosen. ``overlays`` are other results' products whose 1-D ones are drawn over the
    three 1-D panels (an Overlay): (name, their snapshot's products, matched to the panels by key); ``name`` names
    the shown result's curves in the legend."""
    labels = values.coordinate_frame.axis_labels
    symbols = values.coordinate_frame.axis_symbols
    axes = tuple(np.asarray(axis) for _name, axis in values.axes)
    indices = snapshot.state.axis_indices
    layout = rsm_viewer_layout(values.coordinate_frame)
    keys = tuple(key for row in layout for key in row)
    panels = []
    for key, product, (horizontal, vertical) in zip(keys, snapshot.products, _AXES, strict=True):
        if product.panel_key != key:
            raise ValueError("an RSM snapshot's products follow its layout")
        x_axis = AxisProjection(np.asarray(product.x_axis), labels[horizontal], "",
                                edges=_cropped_bounds(product.x_axis, axes[horizontal]))
        if key.role is PanelRole.SLICE_2D:
            normal = slice_normal(horizontal, vertical)
            at = indices[normal]
            span = snapshot.state.ranges[normal] if snapshot.state.ranges else (0, values.shape[normal])
            caption = (f"Mean over {symbols[normal]} "
                       f"[{float(axes[normal][span[0]]):.3f}, {float(axes[normal][span[1]-1]):.3f}]"
                       if snapshot.state.projection else
                       f"{symbols[horizontal]}{symbols[vertical]} slice · {symbols[normal]} = "
                       f"{float(axes[normal][at]):.3f} (index {at})")
            panels.append(KeyedImageProjection(
                key,
                caption,
                np.asarray(product.values),
                x_axis,
                AxisProjection(np.asarray(product.y_axis_or_none), labels[vertical], "",
                               edges=_cropped_bounds(product.y_axis_or_none, axes[vertical])),
                0 if snapshot.state.projection else at,
                () if snapshot.state.projection else tuple(str(index) for index in range(values.shape[normal])),
                navigation=not snapshot.state.projection,
            ))
        else:
            panels.append(KeyedTraceProjection(
                key, "",
                AxisProjection(np.asarray(product.x_axis), labels[horizontal], ""),
                np.asarray(product.values), "Mean I",
                overlays=tuple(KeyedOverlayCurve(
                    other, AxisProjection(np.asarray(drawn.x_axis), labels[horizontal], ""), np.asarray(drawn.values))
                    for other, products in overlays for drawn in products if drawn.panel_key == key),
                name=name))
    status = (f"{values.coordinate_frame.display_name} · shape {values.shape} · "
              + " · ".join(f"{symbol} {axis[0]:.3f}..{axis[-1]:.3f}"
                           for symbol, axis in zip(symbols, axes, strict=True)))
    return KeyedPanelsProjection(layout, tuple(panels), title=title, status=status, color_map=color_map,
                                 log_scale=bool(log_scale), background_enabled=background_enabled,
                                 background_set=background_set, share_axis=bool(share_axis),
                                 plot_modes=tuple(plot_modes), plot_mode=plot_mode)


def _cropped_bounds(axis, source):
    if len(axis) > 1:
        return rsm_axis_bounds(axis)
    half = float(source[1] - source[0]) / 2
    return float(axis[0] - half), float(axis[0] + half)


__all__ = ["rsm_empty_projection", "rsm_keyed_projection", "rsm_panel_coordinates", "rsm_slice_normals",
           "slice_normal"]
