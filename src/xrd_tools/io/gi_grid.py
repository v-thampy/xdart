"""GI-APPEND-AXIS: the grid a GI output's saved results stand on, read for an Append that adopts it.

codex/DESIGN-GI-APPEND-AXES.md (signed off 2026-11-28): an Append to an existing GI output reuses that output's saved
axes instead of re-scouting the grown scan. This reads, without touching any intensity row or detector image, each
output group's axis centers and units and the effective ranges its Run saved (``reduction/config/bai_1d_args`` and
``bai_2d_args``); the plan binding verifies them (``xrd_tools.reduction.core.bind_saved_gi_grid``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Mapping

import numpy as np


@dataclass(frozen=True)
class SavedAxisGroup:
    """One saved output group's axes: centers (float64 copies of the stored float32) and their units."""

    name: str
    axes: tuple[np.ndarray, ...]
    units: tuple[str, ...]
    #: GI-CORRECTIONS-1222 L4: each automatic range's origin from the group's applied state ("admitted_support": a
    #: corrected output's qualified extent, which a reopened Append may not exceed); empty for a legacy grid
    origins: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class SavedGIGrid:
    """The saved grid of a GI output: its groups' axes and the effective ranges its Run recorded."""

    groups: Mapping[str, SavedAxisGroup]
    bai_1d_args: Mapping[str, Any]
    bai_2d_args: Mapping[str, Any]


def _text(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _json_node(config: Any, name: str) -> dict[str, Any]:
    node = None if config is None else config.get(name)
    if node is None:
        return {}
    value = json.loads(_text(node[()]))
    return value if type(value) is dict else {}


def read_saved_gi_grid(target: Any, *, entry: str = "entry") -> SavedGIGrid:
    """``target``'s saved GI grid (axes of every output group and its mode subgroups, and the recorded ranges).

    Refuses (``ValueError``) when the file changes while it is read: its stat identity before and after must agree."""
    import h5py  # noqa: PLC0415
    from xrd_tools.io.output_transaction import capture_target_snapshot  # noqa: PLC0415
    before = capture_target_snapshot(target)
    with h5py.File(target, "r") as handle:
        root = handle.get(entry)
        grid = SavedGIGrid(groups={}, bai_1d_args={}, bai_2d_args={}) if root is None else saved_gi_grid_from(root)
    if capture_target_snapshot(target) != before:
        raise ValueError("the output changed while its saved grazing-incidence grid was read")
    return grid


def saved_gi_grid_from(root: Any) -> SavedGIGrid:
    """The saved GI grid of an open entry group (a caller's own fenced handle)."""
    import h5py  # noqa: PLC0415
    from xrd_tools.io.schema import local_hard_dataset, local_hard_group_path  # noqa: PLC0415
    groups: dict[str, SavedAxisGroup] = {}
    for top, count in (("integrated_1d", 1), ("integrated_2d", 2)):
        group = local_hard_group_path(root, top, role=top)
        if group is None:
            continue
        members = [(top, group)] + [(f"{top}/{name}", child) for name, child in group.items()
                                   if isinstance(child, h5py.Group)]
        for name, node in members:
            axes, units = [], []
            for index in range(1, count + 1):
                axis = local_hard_dataset(node, f"axis_{index}", role=f"{name}/axis_{index}")
                if axis is None:
                    break
                axes.append(np.asarray(axis[()], dtype=np.float64).copy())
                units.append(_text(axis.attrs.get("units", "")))
            if len(axes) == count:
                from xrd_tools.io.gi_record import read_applied_state  # noqa: PLC0415
                applied = read_applied_state(node)
                origins = {} if applied is None else dict(applied["range_origin"])
                groups[name] = SavedAxisGroup(name=name, axes=tuple(axes), units=tuple(units), origins=origins)
    config = local_hard_group_path(root, "reduction/config", role="reduction/config")
    return SavedGIGrid(groups=groups, bai_1d_args=_json_node(config, "bai_1d_args"),
                       bai_2d_args=_json_node(config, "bai_2d_args"))


__all__ = ["SavedAxisGroup", "SavedGIGrid", "read_saved_gi_grid", "saved_gi_grid_from"]
