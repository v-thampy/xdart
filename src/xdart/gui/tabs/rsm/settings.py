"""Saved RSM settings: every page input, the source files, the threshold policy, the calibration window and
Append ⇄ Replace, as one versioned JSON document (G12, ledger row 3: "File ▸ Save/Load Settings and last-session
restore covering every input, the Advanced options and any calibration panel ... mirror the Stitch page").

The inputs are every row of Project, Experiment (the Calibration, the Mask File and the refinement toggle),
Source (with the Selection and the UB group), Processing (Coordinates, three grid counts and the
Normalization group) and Advanced (Offset, the decoder, Angle mapping, frames, column occurrences, Corrections with
Mask hot pixels, chunk and memory). An older document's All-frame hot becomes Mask hot pixels: blank Off, a cutoff
On with it. The Threshold is Int's policy, kept as one state; the calibration window's own ``settings()`` never
hold a per-use confirmation.

File ▸ Save/Load Settings writes and reads it, and the page restores the last session's document at start-up,
through the shared settings owner (``xdart.gui.tools.page_settings``), as Stitch's. This module is RSM's own part:
what it saves and the order it applies in. A document is checked first: a value its row cannot hold (a choice
this version lacks) refuses it whole, naming the row. Unknown keys are ignored, and a missing field or section
(the sources, the threshold, the calibration window, Append ⇄ Replace) keeps the page's own, so an older or
partial document restores what it holds: the scan-43 one the tests ship names no Project.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from xdart.gui.tools.page_settings import (
    SettingsKind, check_fields, document_data_format, restore_sources, restore_write_mode, saved_fields,
    saved_threshold,
)

#: The document's kind and version, and its key in the session file.
RSM_SETTINGS = SettingsKind("xdart-rsm-settings", 2, "rsm_settings", "RSM",
                            sections=("point_images", "gi_corrections", "calibration_setup"))
SESSION_KEY = RSM_SETTINGS.session_key
#: Not saved field by field: the SPEC files row shows the source selection, and the Threshold is one policy.
_NOT_FIELDS = frozenset({"spec_path", "threshold_enabled", "threshold_min", "threshold"})
#: Choices that are the first scan's own column names: a saved name stays whatever that scan records.
_OPEN_CHOICES = frozenset({"monitor", "foil_column", "exposure_column"})


def page_settings(page) -> dict[str, Any]:
    """The page's current settings document."""
    document = RSM_SETTINGS.document(
        page, (key for key in page._fields if key not in _NOT_FIELDS),
        # Append skips an output already gridded with these settings; "Overwrite" is Replace
        write_mode=page.run_bar.write_mode(),
        point_images=page.point_images.document(),
        live_preview=page._live_preview.settings(),
        calibration_setup=page._calibration_document(),
        # GI-CORRECTIONS-1222 M1: the corrections group's applied spec, in its own schema ({}: none)
        gi_corrections={} if page._gi_corrections_spec is None else page._gi_corrections_spec.to_dict(),
        fit_typed_values=_typed_values_document(page),
    )
    if page._output_suggested:  # the Save Path follows the Project until a folder is chosen, and so it does restored
        document["fields"]["output_path"] = ""
    from .page import _UB_TYPED
    if page._value("ub_from") != _UB_TYPED:
        for key, value in zip(("ub_row1", "ub_row2", "ub_row3"), page._ub_typed_rows, strict=True):
            document["fields"][key] = value
    return document


def _project_path(value) -> Path | None:
    root = str(value or "").strip()
    return Path(os.path.abspath(Path(root).expanduser())) if root else None


def _typed_values_document(page) -> dict[str, Any]:
    """The fit windows' typed values (NEXT-1212-RSM-FITTING item 11): a result under the current Project by its
    Project-relative POSIX path, any other (or every one, with Project blank) by its absolute path."""
    label, values = page._typed_store.values()
    root = _project_path(page._value("project_root"))
    saved = {}
    for path, value in values.items():
        key = path
        if root is not None:
            try:
                key = Path(path).relative_to(root).as_posix()
            except ValueError:
                pass
        saved[key] = value
    return {"label": label, "values": saved}


def _typed_values(document) -> tuple[str, dict[str, float]] | None:
    """A document's typed values keyed by absolute path, checked before any field applies; None without the section
    (an older document keeps the page's). A relative key resolves against the document's own Project."""
    from xdart.gui.analysis.snapshot_fit_host import check_typed_values
    if "fit_typed_values" not in document:
        return None
    section = document["fit_typed_values"]
    if not isinstance(section, dict):
        raise ValueError("Typed values: the section is malformed")
    label, values = check_typed_values(section.get("label", ""), section.get("values", {}))
    root = _project_path(document.get("fields", {}).get("project_root"))
    resolved = {}
    for key, value in values.items():
        path = Path(key)
        if not path.is_absolute():
            if path.anchor or ".." in path.parts or "\\" in key:
                raise ValueError(f"Typed values: {key} is neither a Project-relative path without .. nor an absolute "
                                 "path")
            if root is None:
                raise ValueError(f"Typed values: {key} is relative to Project, and these settings name no Project")
            path = root / path
        absolute = os.path.abspath(path)
        if absolute in resolved and resolved[absolute] != value:
            raise ValueError(f"Typed values: conflicting values for {path.name}")
        resolved[absolute] = value
    return label, resolved


def apply_page_settings(page, document: Any) -> None:
    """Restore a settings document onto the page (see the module docstring)."""
    document = RSM_SETTINGS.validate(document)
    typed = _typed_values(document)  # refused before any field applies
    before = tuple(page._value(key) for key in ("project_root", "geometry_path"))
    binding = document.get("calibration_setup", {})
    if (not isinstance(binding.get("identity"), (list, type(None)))
            or not isinstance(binding.get("mask_default"), (str, type(None)))):
        raise ValueError("RSM calibration setup identity is malformed")
    with page._defer_calibration_setup():
        _apply_settings_fields(page, document)
    if typed is not None:
        page._typed_store.set_values(*typed)
    after = tuple(page._value(key) for key in ("project_root", "geometry_path"))
    if "geometry_path" in document.get("fields", {}) or before != after:
        page._load_calibration_selection(restored=binding)
    else:
        page._show_calibration_origins()
        page._edited()


def _check_grid_ranges(page, fields):
    """A saved grid-range bound (RSM-HKL-GRID-RANGE-1228) is blank or a number, refused before anything is applied, as a
    choice is: the page holds the bounds as numbers."""
    from xdart.gui.tabs.rsm.page import _FRAMES, _GRID_RANGE_KEYS
    symbols = _FRAMES[fields.get("coordinates", page._value("coordinates"))].axis_symbols
    for (low, high, _auto), symbol in zip(_GRID_RANGE_KEYS, symbols, strict=True):
        for key, part in ((low, "Low"), (high, "High")):
            try:
                page._grid_range_value(key, fields.get(key))
            except ValueError as error:
                raise ValueError(f"Grid range {symbol} {part}: {error}") from None


def _apply_settings_fields(page, document):
    preview_enabled = page._live_preview.settings_enabled(document)
    formats, conflict = document_data_format(document)  # first: an older document's Source kind, migrated (or refused)
    fields = saved_fields(page, document, _NOT_FIELDS)
    fields.update(formats)
    output = fields.get("output_path")
    if document["version"] < 2 and isinstance(output, str) and output.strip().lower().endswith(".nexus"):
        # Version 1 stored a result filename. A folder written by a 1.2.10 development build can already exist.
        path = Path(output.strip()).expanduser()
        root = Path(str(fields.get("project_root", page._value("project_root")) or "")).expanduser()
        if not (root / path).is_dir():
            fields["output_path"] = str(path.parent)
    hot = document.get("fields", {}).get("static_hot")  # All-frame hot before 1.2.29 (HOT-PIXEL-MASK-1229)
    if isinstance(hot, str):
        fields.setdefault("hot_pixels", "On" if hot.strip() else "Off")
        if hot.strip():
            fields.setdefault("hot_cutoff", hot.strip())
    legacy = document.get("fields", {}).get("grid")
    if legacy is not None:
        from xdart.gui.tabs.rsm.page import _GRID_FIELDS, _GRIDS
        if legacy not in _GRIDS:
            raise ValueError(f"Grid: {legacy!r} is not one of its choices")
        for key, value in zip(_GRID_FIELDS, _GRIDS[legacy], strict=True):
            fields.setdefault(key, str(value))
    check_fields(page, fields, _OPEN_CHOICES)
    _check_grid_ranges(page, fields)
    if "point_images" in document:
        page.point_images.restore(document["point_images"])
    if "gi_corrections" in document:  # absent from settings older than GI-CORRECTIONS-1222: unchanged
        from xrd_tools.corrections.grazing import GICorrections
        saved = document["gi_corrections"]
        page._apply_gi_corrections(GICorrections.from_dict(saved) if saved else None)
    first = ("data_format", "nexus_entry", "input_mode")  # before sources: format and optional entry
    for key in first:
        if key in fields:
            page.set_field(key, fields[key])
    if "sources" in document:  # a document without them keeps the page's
        restore_sources(page, document)
    for key in page._fields:  # the page's own order: a document's (sorted in its file) is no order of the page's
        if key in fields and key not in (*first, "normalization"):
            page.set_field(key, fields[key])
    if "normalization" in fields:  # last, as Stitch's: once the Source names the columns it reads
        page.set_field("normalization", fields["normalization"])
    state = saved_threshold(document)
    if state is not None:
        page._threshold_state = state
        page._render_threshold()
    if "calibration" in document:  # a document without it keeps the window's
        page._set_calibration_settings(document["calibration"])
    restore_write_mode(page, document)
    page._live_preview.apply_settings(preview_enabled)
    page._set_format_choice(conflict)  # and page._edited(), as before


__all__ = ["RSM_SETTINGS", "SESSION_KEY", "apply_page_settings", "page_settings"]
