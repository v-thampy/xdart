"""Blocking, Qt-free retained-scan analysis operations.

The public values in this module are deliberately operation-specific.  Source
handles are local to one call, results are detached values, and no operation
writes an artifact or participates in acquisition.
"""

from __future__ import annotations

import inspect
import math
import os
import re
import threading
from contextlib import contextmanager
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from itertools import islice
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from xrd_tools.analysis.canonical_fingerprint import (
    InvalidCanonicalValue,
    _CANONICAL_PREFIX,
    _OUTPUT_QNAN_BITS,
    _PublicFingerprintContainer,
    _canonical_array,
    _canonical_bytes,
    _canonical_charge,
    _canonical_frame,
    _canonical_frame_charge,
    _canonical_stream,
    _digest,
    _public_fingerprint_projection,
    analysis_canonical_fingerprint,
)
from xrd_tools.analysis.plans import RoiSignal, run_roi_signals
from xrd_tools.core.scan import ScanFrame, SourceCapabilities, SourceKind, SourceSpec, coerce_source_kind
from xrd_tools.io.metadata import read_image_metadata_observed
from xrd_tools.io.stat_identity import identity_ctime_ns
from xrd_tools.sources.discover import discover_scans
from xrd_tools.sources.registry import guess_source_kind, open_source
from xrd_tools.sources.selection import image_series_spec
__all__ = [
    "AnalysisDisposition", "AnalysisSourceLeaseRefused", "AnalysisSourceReceipt", "metadata_table_answers",
    "MetadataColumn", "MetadataTablePlan",
    "MetadataTableResult", "MetadataTableRequalificationPlan", "metadata_table_physical_names",
    "MetadataTableRequalificationResult", "ScanPlotPlan", "ScanPlotResult", "RoiPreviewPlan",
    "RoiPreviewResult", "RoiScanPlan", "RoiScanResult", "run_metadata_table",
    "run_metadata_table_requalification", "run_scan_plot", "run_roi_preview", "run_roi_scan",
    "numeric_scan_columns", "scan_plot_defaults", "scan_frame_rows",
    "scan_table_columns", "write_scan_table_csv", "metadata_plot_columns", "metadata_table_from_frames",
    "metadata_table_from_frame_views",
    "analysis_canonical_fingerprint", "requalified_analysis_source", "metadata_receipt_answers",
]
# SSRL SPEC scans commonly expose roughly 60 point columns plus the complete
# 159-motor #O/#P snapshot.  Keep that physical catalog admissible while the
# independent 64 MiB canonical table budget remains the actual memory bound.
_MAX_TABLE_ROWS, _MAX_TABLE_COLUMNS = 100_000, 256
# An explicit projection is request authority, not a discovered physical
# catalog.  Keep its accepted 127-selector boundary independent of the wider
# full-table capacity required by Stitch geometry metadata.
_MAX_METADATA_PROJECTION_COLUMNS = 128
_MAX_CANDIDATES, _MAX_CANDIDATE_BYTES = 256, 1 << 20
_MAX_TABLE_BYTES = _MAX_PLOT_BYTES = 64 << 20
_MAX_PREVIEW_BYTES = _MAX_ROI_BYTES = 64 << 20
_MAX_PLOT_TRACES, _METADATA_INPUT_BYTES = 16, 1 << 20
_CANONICAL_TAGS = {
    type(None): 0x00, bool: 0x01, int: 0x02, float: 0x03, str: 0x04,
    bytes: 0x05, Path: 0x06, Enum: 0x07, tuple: 0x08,
    Mapping: 0x09, np.ndarray: 0x0A,
}
FileRevision = tuple[int, int, int, int, int, int]
class AnalysisSourceLeaseRefused(RuntimeError):
    """An exact retained source could not remain qualified for one body."""
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)
class AnalysisDisposition(str, Enum):
    COMPLETED = "completed"
    REFUSED = "refused"
    CANCELLED = "cancelled"
def _missing_numeric_array(size: int) -> np.ndarray:
    result = np.empty(int(size), dtype="<f8")
    result.view("<u8")[:] = _OUTPUT_QNAN_BITS
    return result
def _owned(array: Any, *, dtype=None) -> np.ndarray:
    result = np.array(array, dtype=dtype, copy=True, order="C")
    if result.dtype.kind == "O":
        raise ValueError("object arrays are not publishable")
    result.flags.writeable = False
    return result
def _owned_missing(array: Any) -> np.ndarray:
    result = np.array(array, dtype="<f8", copy=True, order="C")
    result.view("<u8")[np.isnan(result)] = _OUTPUT_QNAN_BITS
    result.flags.writeable = False
    return result
def _freeze(value: Any, active: set[int] | None = None) -> Any:
    active = set() if active is None else active
    if isinstance(value, np.generic):
        raise InvalidCanonicalValue("NumPy scalar is not canonical")
    if isinstance(value, (Mapping, list, tuple)):
        if id(value) in active:
            raise InvalidCanonicalValue("cyclic value")
        active.add(id(value))
        try:
            if isinstance(value, Mapping):
                if any(type(key) is not str for key in value):
                    raise InvalidCanonicalValue("mapping keys must be exact str")
                return MappingProxyType({key: _freeze(item, active) for key, item in value.items()})
            return tuple(_freeze(item, active) for item in value)
        finally:
            active.remove(id(value))
    if isinstance(value, np.ndarray):
        _canonical_frame(value, set())
        return _owned(value)
    if value is None or type(value) in {bool, int, float, str, bytes} or isinstance(value, (Path, Enum)):
        _canonical_frame(value, set())
        return value
    raise InvalidCanonicalValue(f"unsupported value {type(value)!r}")
def _freeze_spec(spec: SourceSpec) -> SourceSpec:
    return SourceSpec(
        spec.uri, spec.kind, metadata_uri=spec.metadata_uri, entry=spec.entry,
        options=_freeze(dict(spec.options)),
    )
def _tuple_once(value: Any) -> tuple[Any, ...]:
    if type(value) not in {tuple, list}:
        raise InvalidCanonicalValue("value must be an exact tuple or list")
    return tuple(value)


def _metadata_column_projection(
    value: object,
) -> tuple[tuple[str, int], ...] | None:
    if value is None:
        return None
    if type(value) is not tuple:
        raise InvalidCanonicalValue(
            "metadata column projection must be an exact tuple"
        )
    if len(value) + 1 > _MAX_METADATA_PROJECTION_COLUMNS:
        raise InvalidCanonicalValue(
            "metadata column projection exceeds the table column bound"
        )
    projection: list[tuple[str, int]] = []
    for item in value:
        if (
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not str
            or not item[0]
            or item[0].strip() != item[0]
            or type(item[1]) is not int
            or item[1] < 0
        ):
            raise InvalidCanonicalValue(
                "metadata column projection contains an invalid selector"
            )
        projection.append((item[0], item[1]))
    result = tuple(projection)
    if len(set(result)) != len(result):
        raise InvalidCanonicalValue(
            "metadata column projection contains a duplicate selector"
        )
    return result
def _path_revision(path: Path) -> FileRevision | None:
    try:
        state = Path(path).stat()
    except OSError:
        return None
    return (
        state.st_mode, state.st_dev, state.st_ino, state.st_size,
        state.st_mtime_ns, identity_ctime_ns(state.st_ctime_ns),
    )
def _lexical_absolute(path: Path | str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(os.fspath(path))))
@dataclass(frozen=True, slots=True)
class CandidateProjection:
    source_spec: SourceSpec
    fingerprint: str
    storage_bytes: int
@dataclass(frozen=True, slots=True)
class AnalysisSourceReceipt:
    schema_version: str
    source_spec: SourceSpec
    source_spec_digest: str
    lexical_root: Path
    resolved_root: Path
    resolved_kind: SourceKind
    resolved_entry: str | None
    resolved_scan: str | None
    primary_state: FileRevision | None
    primary_post_state: FileRevision | None
    labels: tuple[int, ...]
    labels_digest: str
    catalog_digest: str
    metadata_observation_modes: tuple[str, ...]
    dependency_revisions: tuple[
        tuple[Path, Path, FileRevision | None], ...
    ]
    source_fingerprint: str
    #: NEXT-1219-SPEC-OCCURRENCE, in memory only (never stored, digested or compared): for a SPEC primary read
    #: from one captured view, the proof of its scan occurrence (``xrd_tools.io.metadata.SpecOccurrence``), and
    #: the source's identity with the SPEC file's own revision fields replaced by that occurrence's content
    spec_occurrence: Any = field(default=None, compare=False)
    occurrence_fingerprint: str | None = field(default=None, compare=False)
@dataclass(frozen=True, slots=True)
class MetadataColumn:
    name: str
    kind: str
    missing: str
    numeric: np.ndarray | None
    text: tuple[str | None, ...] | None
    storage_bytes: int
@dataclass(frozen=True, slots=True)
class MetadataTablePlan:
    source: SourceSpec | str | Path
    selection: str = "exact"
    kind: SourceKind | str | None = None
    recursive: bool = False
    entry: str | None = None
    scan: str | None = None
    image_dir: str | Path | None = None
    image_stem: str | None = None
    source_root: str | Path | None = None
    metadata_format: str | None = None
    column_projection: tuple[tuple[str, int], ...] | None = None
    def __post_init__(self) -> None:
        if isinstance(self.source, SourceSpec):
            options = dict(self.source.options)
            if "metadata_column_projection" in options:
                if options["metadata_column_projection"] is None:
                    raise InvalidCanonicalValue(
                        "embedded metadata column projection cannot be None"
                    )
                options["metadata_column_projection"] = (
                    _metadata_column_projection(
                        options["metadata_column_projection"]
                    )
                )
            object.__setattr__(
                self,
                "source",
                _freeze_spec(
                    SourceSpec(
                        self.source.uri,
                        self.source.kind,
                        metadata_uri=self.source.metadata_uri,
                        entry=self.source.entry,
                        options=options,
                    )
                ),
            )
        object.__setattr__(
            self,
            "column_projection",
            _metadata_column_projection(self.column_projection),
        )
@dataclass(frozen=True, slots=True)
class MetadataTableResult:
    disposition: AnalysisDisposition
    code: str
    diagnostics: tuple[str, ...] = ()
    receipt: AnalysisSourceReceipt | None = None
    labels: tuple[int, ...] = ()
    columns: tuple[MetadataColumn, ...] = ()
    declared_scanned_positioner: str | None = None
    selected_scanned_positioner: str | None = None
    candidates: tuple[CandidateProjection, ...] = ()
    policy_fingerprint: str = ""
    table_fingerprint: str = ""
    storage_bytes: int = 0
    #: Physical SPEC or NeXus columns in read order, before projection or joining fixed positions.
    #: Kept in memory and excluded from persisted identity.
    physical_column_names: tuple[str, ...] | None = field(default=None, compare=False)
@dataclass(frozen=True, slots=True)
class MetadataTableRequalificationPlan:
    receipt: AnalysisSourceReceipt
    table_fingerprint: str
    def __post_init__(self) -> None:
        if type(self.receipt) is not AnalysisSourceReceipt:
            raise TypeError("metadata requalification requires an exact receipt")
        if type(self.table_fingerprint) is not str or not self.table_fingerprint:
            raise ValueError("metadata requalification requires a table fingerprint")
@dataclass(frozen=True, slots=True)
class MetadataTableRequalificationResult:
    disposition: AnalysisDisposition
    code: str
    receipt: AnalysisSourceReceipt | None = None
    table_fingerprint: str = ""
@dataclass(frozen=True, slots=True)
class ScanPlotPlan:
    x: str | None = None
    y: tuple[str, ...] = ()
    normalization: str | None = None
    def __post_init__(self) -> None:
        values = _tuple_once(self.y)
        if any(type(value) is not str for value in values) or any(
            value is not None and type(value) is not str
            for value in (self.x, self.normalization)
        ):
            raise InvalidCanonicalValue("scan plot names must be exact strings")
        object.__setattr__(self, "y", values)
@dataclass(frozen=True, slots=True)
class ScanPlotResult:
    disposition: AnalysisDisposition
    code: str
    diagnostics: tuple[str, ...] = ()
    table_fingerprint: str = ""
    roi_fingerprint: str | None = None
    x_name: str = ""
    x: np.ndarray | None = None
    trace_names: tuple[str, ...] = ()
    trace_origins: tuple[str, ...] = ()
    original_identities: tuple[str, ...] = ()
    traces: tuple[np.ndarray, ...] = ()
    normalization: str | None = None
    normalization_invalid_count: int = 0
    policy_fingerprint: str = ""
    storage_bytes: int = 0
@dataclass(frozen=True, slots=True)
class RoiPreviewPlan:
    receipt: AnalysisSourceReceipt
    table_fingerprint: str
    labels: tuple[int, ...]
    label: int
    def __post_init__(self) -> None:
        labels = _tuple_once(self.labels)
        if any(type(value) is not int for value in labels) or type(self.label) is not int:
            raise InvalidCanonicalValue("ROI labels must be exact integers")
        object.__setattr__(self, "labels", labels)
    @classmethod
    def from_table(cls, table: MetadataTableResult, *, label: int) -> "RoiPreviewPlan":
        if table.receipt is None:
            raise ValueError("completed metadata table required")
        return cls(table.receipt, table.table_fingerprint, table.labels, label)
@dataclass(frozen=True, slots=True)
class RoiPreviewResult:
    disposition: AnalysisDisposition
    code: str
    diagnostics: tuple[str, ...] = ()
    receipt: AnalysisSourceReceipt | None = None
    table_fingerprint: str = ""
    labels: tuple[int, ...] = ()
    label: int | None = None
    image: np.ndarray | None = None
    policy_fingerprint: str = ""
    result_fingerprint: str = ""
    storage_bytes: int = 0
@dataclass(frozen=True, slots=True)
class RoiScanPlan:
    receipt: AnalysisSourceReceipt
    table_fingerprint: str
    labels: tuple[int, ...]
    selected_labels: tuple[int, ...] | None
    signals: tuple[RoiSignal, ...]
    mask: Any = None
    mask_saturation: bool = False
    def __post_init__(self) -> None:
        labels = _tuple_once(self.labels)
        selected = None if self.selected_labels is None else _tuple_once(self.selected_labels)
        signals = _tuple_once(self.signals)
        if any(type(value) is not int for value in labels + (() if selected is None else selected)):
            raise InvalidCanonicalValue("ROI labels must be exact integers")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "selected_labels", selected)
        object.__setattr__(self, "signals", signals)
        if isinstance(self.mask, np.ndarray):
            object.__setattr__(self, "mask", _owned(self.mask))
    @classmethod
    def from_table(
        cls, table: MetadataTableResult, *, signals: tuple[RoiSignal, ...],
        selected_labels: tuple[int, ...] | None = None, mask: Any = None,
        mask_saturation: bool = False,
    ) -> "RoiScanPlan":
        if table.receipt is None:
            raise ValueError("completed metadata table required")
        return cls(table.receipt, table.table_fingerprint, table.labels,
                   selected_labels, signals, mask, mask_saturation)
@dataclass(frozen=True, slots=True)
class RoiScanResult:
    disposition: AnalysisDisposition
    code: str
    diagnostics: tuple[str, ...] = ()
    receipt: AnalysisSourceReceipt | None = None
    table_fingerprint: str = ""
    requested_labels: tuple[int, ...] = ()
    completed_labels: tuple[int, ...] = ()
    signal_names: tuple[str, ...] = ()
    signal_values: tuple[np.ndarray, ...] = ()
    valid_counts: tuple[np.ndarray, ...] = ()
    no_raw_labels: tuple[int, ...] = ()
    policy_fingerprint: str = ""
    result_fingerprint: str = ""
    storage_bytes: int = 0
class _Refusal(Exception):
    def __init__(self, code: str, diagnostics: tuple[str, ...] = ()):
        self.code, self.diagnostics = code, diagnostics
@dataclass(slots=True)
class _Snapshot:
    source: Any
    receipt: AnalysisSourceReceipt
    catalog: tuple[tuple[str, tuple[Any, ...]], ...]
    scanned: tuple[str, ...]
    revisions: tuple[tuple[Path, Path, FileRevision | None], ...]
    physical_names: tuple[str, ...] | None = None
def _valid_cancel(token: threading.Event | None) -> bool:
    return token is None or type(token) is threading.Event
def _notify(callback: Callable[[int, int], None] | None, done: int, total: int) -> None:
    if callback is not None:
        try:
            callback(done, total)
        except Exception:
            pass
def _close(source: Any) -> None:
    close = getattr(source, "close", None)
    if callable(close):
        close()
def _resolve_spec_scan(requested: str | None, scans: tuple[str, ...]) -> str | None:
    if requested is None:
        return scans[0] if len(scans) == 1 else None
    if "." in requested:
        return requested if scans.count(requested) == 1 else None
    matches = tuple(value for value in scans if value == requested or value.startswith(requested + "."))
    return matches[0] if len(matches) == 1 else None
def _resolve_nexus_entry(requested: str | None, entries: tuple[str, ...]) -> str | None:
    if requested is None:
        return entries[0] if len(entries) == 1 else None
    return requested if entries.count(requested) == 1 else None
def _candidate(
    spec: SourceSpec, *, remaining_bytes: int | None = None,
) -> CandidateProjection:
    frozen = _freeze_spec(spec)
    identity = (
        str(frozen.uri), frozen.kind, frozen.metadata_uri, frozen.entry,
        dict(frozen.options),
    )
    charge = _canonical_charge(identity)
    if remaining_bytes is not None and charge > remaining_bytes:
        raise _Refusal("SOURCE_CANDIDATE_LIMIT_EXCEEDED")
    return CandidateProjection(frozen, _digest(identity), charge)
def _select(plan: MetadataTablePlan) -> tuple[
    SourceSpec | None, tuple[CandidateProjection, ...], str | None, Any | None,
    FileRevision | None,
]:
    opened = selected_source = None
    selected_revision = None
    try:
        if type(plan.selection) is not str or plan.selection not in {"exact", "image_series", "directory"} or type(plan.recursive) is not bool:
            raise _Refusal("INVALID_SOURCE_SELECTION")
        if (
            plan.column_projection is not None
            and plan.selection != "exact"
        ):
            raise _Refusal("INVALID_SOURCE_SELECTION")
        series_container = False
        if isinstance(plan.source, SourceSpec):
            if plan.selection != "exact" or plan.recursive or any(value is not None for value in (plan.kind, plan.entry, plan.scan, plan.image_dir, plan.image_stem, plan.source_root, plan.metadata_format)):
                raise _Refusal("INVALID_SOURCE_SELECTION")
            spec = _freeze_spec(plan.source)
            if plan.column_projection is not None:
                options = dict(spec.options)
                existing = options.get("metadata_column_projection")
                if (
                    existing is not None
                    and tuple(existing) != plan.column_projection
                ):
                    raise _Refusal("INVALID_SOURCE_SELECTION")
                options["metadata_column_projection"] = plan.column_projection
                spec = SourceSpec(
                    spec.uri,
                    spec.kind,
                    metadata_uri=spec.metadata_uri,
                    entry=spec.entry,
                    options=options,
                )
        elif plan.selection == "image_series":
            spec = image_series_spec(plan.source, metadata_format=plan.metadata_format)
            options = dict(spec.options)
            if plan.source_root is not None:
                options["source_root"] = plan.source_root
            series_container = coerce_source_kind(spec.kind) is SourceKind.NEXUS_STACK
            kind = guess_source_kind(spec.uri) if series_container else spec.kind
            spec = SourceSpec(
                spec.uri, kind, metadata_uri=spec.metadata_uri,
                entry=plan.entry, options=options,
            )
        elif plan.selection == "directory":
            if plan.kind is None:
                raise _Refusal("INVALID_SOURCE_SELECTION")
            specs = discover_scans(
                plan.source, coerce_source_kind(plan.kind), recursive=plan.recursive,
                metadata_format=plan.metadata_format,
            )
            projected: list[CandidateProjection] = []
            charge = 0
            for raw in specs:
                if len(projected) == _MAX_CANDIDATES:
                    raise _Refusal("SOURCE_CANDIDATE_LIMIT_EXCEEDED")
                item = _candidate(
                    raw, remaining_bytes=_MAX_CANDIDATE_BYTES - charge,
                )
                charge += item.storage_bytes
                projected.append(item)
            return None, tuple(projected), (
                "SOURCE_NOT_FOUND" if not projected else "SOURCE_SELECTION_REQUIRED"
            ), None, None
        else:
            kind = coerce_source_kind(plan.kind) if plan.kind is not None else guess_source_kind(plan.source)
            options = {
                key: value for key, value in {
                    "scan": plan.scan, "image_dir": plan.image_dir,
                    "image_stem": plan.image_stem, "source_root": plan.source_root,
                    "metadata_format": plan.metadata_format,
                    "metadata_column_projection": plan.column_projection,
                }.items() if value is not None
            }
            spec = SourceSpec(plan.source, kind, entry=plan.entry, options=options)
        kind = coerce_source_kind(spec.kind)
        if (
            "metadata_column_projection" in dict(spec.options)
            and kind is not SourceKind.SPEC
        ):
            raise _Refusal("INVALID_SOURCE_SELECTION")
        if kind in {SourceKind.MEMORY, SourceKind.TILED, SourceKind.LIVE, SourceKind.UNKNOWN}:
            raise _Refusal("SOURCE_KIND_UNSUPPORTED")
        if kind is SourceKind.SPEC:
            from xrd_tools.io.spec import list_spec_scans
            options = dict(spec.options); selected = _resolve_spec_scan(options.get("scan"), tuple(list_spec_scans(spec.uri)))
            if selected is None: raise _Refusal("SOURCE_SELECTION_REQUIRED")
            spec = SourceSpec(spec.uri, kind, metadata_uri=spec.metadata_uri, entry=spec.entry, options={**options, "scan": selected})
        if kind in {SourceKind.NEXUS_STACK, SourceKind.EIGER_MASTER, SourceKind.PROCESSED_NEXUS}:
            from xrd_tools.io.nexus import list_entries
            selected_revision = _path_revision(
                Path(spec.uri).expanduser().resolve(strict=False)
            )
            if selected_revision is None:
                raise _Refusal("SOURCE_NOT_FOUND")
            if kind is SourceKind.PROCESSED_NEXUS and coerce_source_kind(
                guess_source_kind(spec.uri)
            ) is not kind:
                raise _Refusal("SOURCE_IDENTITY_MISMATCH")
            entry = _resolve_nexus_entry(spec.entry, tuple(list_entries(spec.uri)))
            if entry is None: raise _Refusal("SOURCE_SELECTION_REQUIRED")
            if kind in {SourceKind.NEXUS_STACK, SourceKind.EIGER_MASTER}:
                from xrd_tools.sources.nexus import NexusStackSource
                opened = open_source(SourceSpec(
                    spec.uri, kind, metadata_uri=spec.metadata_uri,
                    entry=entry, options=dict(spec.options),
                ))
                if type(opened) is NexusStackSource:
                    cursor = opened.open_cursor().open()
                    _close(opened); opened = None
                    selected_source = _CursorSource(cursor)
                else:
                    selected_source, opened = opened, None
                descriptor = getattr(selected_source, "descriptor", None)
                if descriptor is None:
                    raise _Refusal("SOURCE_IDENTITY_MISMATCH")
                actual = coerce_source_kind(descriptor.kind)
                # A raw-stack request on a DECTRIS Eiger master reads the master its content says it is: the kind a
                # name suggests, the Folder's raw-stack pick, an Int profile's nexus_stack (NEXT-1217-EIGER-SOURCES).
                # One way only: an Eiger claim on a plain stack stays refused.
                eiger_refinement = kind is SourceKind.NEXUS_STACK and actual is SourceKind.EIGER_MASTER
                if (
                    (not series_container and not eiger_refinement and actual is not kind)
                    or descriptor.resolved_entry != entry
                ):
                    raise _Refusal("SOURCE_IDENTITY_MISMATCH")
                kind = actual
            spec = SourceSpec(
                spec.uri, kind, metadata_uri=spec.metadata_uri, entry=entry,
                options=dict(spec.options),
            )
        return _freeze_spec(spec), (), None, selected_source, selected_revision
    except _Refusal:
        _close(selected_source); _close(opened)
        raise
    except OSError:
        _close(selected_source); _close(opened)
        raise _Refusal("SOURCE_NOT_FOUND")
    except (InvalidCanonicalValue, TypeError, ValueError):
        _close(selected_source); _close(opened)
        raise _Refusal("INVALID_CANONICAL_VALUE")
    except BaseException:
        _close(selected_source); _close(opened)
        raise
def metadata_receipt_answers(receipt: AnalysisSourceReceipt, requested: SourceSpec) -> bool:
    """Whether a metadata table's ``receipt`` answers the exact ``requested`` source.

    Only what ``_select`` resolves for a NeXus container may differ: the entry it chose when the request left it
    blank (a Folder's discovered candidates do), and a raw-stack request read as the Eiger master its content says
    it is (NEXT-1217-EIGER-SOURCES). Everything else must be equal.
    """
    if type(receipt) is not AnalysisSourceReceipt or type(requested) is not SourceSpec:
        return False
    resolved = receipt.source_spec
    if resolved == requested:
        return True
    asked = _freeze_spec(requested)
    try:
        asked_kind, resolved_kind = coerce_source_kind(asked.kind), coerce_source_kind(resolved.kind)
    except (TypeError, ValueError):
        return False
    if asked_kind not in {SourceKind.NEXUS_STACK, SourceKind.EIGER_MASTER, SourceKind.PROCESSED_NEXUS}:
        return False
    kind_answers = resolved_kind is asked_kind or (
        asked_kind is SourceKind.NEXUS_STACK and resolved_kind is SourceKind.EIGER_MASTER)
    return bool(
        kind_answers and (asked.entry is None or asked.entry == resolved.entry)
        and (resolved.uri, resolved.metadata_uri, dict(resolved.options))
        == (asked.uri, asked.metadata_uri, dict(asked.options))
    )
def _metadata_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        if value.dtype.kind not in "biuf":
            raise _Refusal("INVALID_CANONICAL_VALUE")
        value = value.item()
    if type(value) is float and not math.isfinite(value):
        return None
    if type(value) not in {type(None), bool, int, float, str, bytes}:
        raise _Refusal("INVALID_CANONICAL_VALUE")
    return value


def _metadata_row(values: Mapping[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for key, value in values.items():
        if key == "point_images":
            # Structured source provenance lives in SourceSpec/ScanFrame, not a scalar motor table.
            continue
        if type(key) is not str:
            raise _Refusal("INVALID_CANONICAL_VALUE")
        row[key] = _metadata_scalar(value)
    return row


def _physical_metadata_catalog(
    source: Any,
    labels: tuple[int, ...],
    projection: object = None,
    *,
    cancel_token: threading.Event | None = None,
) -> tuple[tuple[tuple[str, tuple[Any, ...]], ...] | None, tuple[str, ...] | None]:
    """Detach an occurrence-aware source table without collapsing names; with it, the source's physical column
    names in order, before any projection (NORMALIZATION-TRANSM-1229)."""

    raw = getattr(source, "physical_metadata_columns", None)
    if raw is None:
        if projection is not None:
            raise _Refusal("METADATA_COLUMN_PROJECTION_UNSUPPORTED")
        return None, None
    raw = raw() if callable(raw) else raw
    if type(raw) is not tuple:
        raise _Refusal("INVALID_CANONICAL_VALUE")
    fixed = getattr(source, "fixed_motor_positions", ())
    fixed = fixed() if callable(fixed) else fixed
    if type(fixed) is not tuple:
        raise _Refusal("INVALID_CANONICAL_VALUE")
    physical_names: set[str] = set()
    combined: list[tuple[str, object, bool]] = []
    for item in raw:
        if cancel_token is not None and cancel_token.is_set():
            raise _Refusal("CANCELLED")
        if type(item) is not tuple or len(item) != 2 or type(item[0]) is not str:
            raise _Refusal("INVALID_CANONICAL_VALUE")
        physical_names.add(item[0])
        combined.append((item[0], item[1], False))
    ordered_physical = tuple(name for name, _values, _fixed in combined)
    fixed_names: set[str] = set()
    for item in fixed:
        if cancel_token is not None and cancel_token.is_set():
            raise _Refusal("CANCELLED")
        if (
            type(item) is not tuple
            or len(item) != 2
            or type(item[0]) is not str
            or not item[0]
            or item[0].strip() != item[0]
            or type(item[1]) is not float
            or not math.isfinite(item[1])
            or item[0] in fixed_names
        ):
            raise _Refusal("INVALID_CANONICAL_VALUE")
        fixed_names.add(item[0])
        if item[0] not in physical_names:
            combined.append((item[0], item[1], True))
    if projection is not None:
        try:
            projection = _metadata_column_projection(projection)
        except InvalidCanonicalValue:
            raise _Refusal("INVALID_CANONICAL_VALUE")
        assert projection is not None
        requested: dict[str, int] = {}
        for name, occurrence in projection:
            requested[name] = max(requested.get(name, -1), occurrence)
        seen: dict[str, int] = {}
        selected = []
        for item in combined:
            occurrence = seen.get(item[0], 0)
            seen[item[0]] = occurrence + 1
            if item[0] in requested and occurrence <= requested[item[0]]:
                selected.append(item)
        if any(seen.get(name, 0) <= occurrence for name, occurrence in projection):
            raise _Refusal("METADATA_COLUMN_PROJECTION_INVALID")
        combined = selected
    if len(combined) + 1 > _MAX_TABLE_COLUMNS:
        raise _Refusal("METADATA_COLUMN_LIMIT_EXCEEDED")
    result: list[tuple[str, tuple[Any, ...]]] = []
    value_floor_extra = 0
    for name, source_values, is_fixed in combined:
        if cancel_token is not None and cancel_token.is_set():
            raise _Refusal("CANCELLED")
        if (
            type(name) is not str
            or not name
            or name.strip() != name
            or (
                not is_fixed
                and (
                    type(source_values) is not np.ndarray
                    or source_values.ndim != 1
                    or len(source_values) != len(labels)
                )
            )
        ):
            raise _Refusal("INVALID_CANONICAL_VALUE")
        values: list[Any] = []
        raw_values = (
            (source_values for _index in labels)
            if is_fixed
            else source_values
        )
        for row_index, raw_value in enumerate(raw_values):
            if (
                cancel_token is not None
                and row_index % 1024 == 0
                and cancel_token.is_set()
            ):
                raise _Refusal("CANCELLED")
            value = _metadata_scalar(raw_value)
            values.append(value)
            if type(value) not in {int, float}:
                text = None if value is None else str(value)
                value_floor_extra += max(
                    0, _canonical_frame_charge(text) - 8
                )
        result.append((name, tuple(values)))
        floor = len(labels) * (len(result) + 1) * 8 + value_floor_extra
        if len(_CANONICAL_PREFIX) + floor > _MAX_TABLE_BYTES:
            raise _Refusal("METADATA_TABLE_LIMIT_EXCEEDED")
    return tuple(result), ordered_physical
class _CursorSource:
    def __init__(self, cursor):
        self.cursor = cursor
        try:
            self.descriptor = cursor.descriptor
            self.provider = cursor.metadata_provider()
            self.path = self.descriptor.path
            self.kind = self.descriptor.kind
            self.name = self.descriptor.scan_name
            self.frame_indices = range(self.descriptor.frame_count)
            self.scanned_axes = tuple(self.provider.motors())
            self.capabilities = SourceCapabilities(supports_random_access=True, supports_chunks=True, has_metadata=True, has_raw_references=True)
        except BaseException:
            cursor.close()
            raise
    def metadata_for(self, label, *, max_input_bytes=None):
        return self.provider.complete_metadata_for(label)
    def load_frame(self, label): return self.cursor.read_frame(label)
    def load_native_frame(self, label): return self.cursor.read_frame(label)
    def raw_locator_for(self, label): return self.path, int(label)
    def frame_for(self, label):
        return ScanFrame(index=int(label), metadata=dict(self.metadata_for(label)),
                         source_path=self.path, source_frame_index=int(label),
                         source_identity=self.name, loader=lambda frame: self.load_frame(frame.index))
    def close(self): self.cursor.close()
def _snapshot(
    spec: SourceSpec, *, cancel_token: threading.Event | None = None,
    selected_source: Any | None = None,
    selected_revision: FileRevision | None = None,
    live_member=None,
) -> _Snapshot:
    from xrd_tools.io.spec import SpecCaptureFailed, spec_file_view

    lexical = _lexical_absolute(spec.uri)
    resolved = lexical.resolve(strict=False)
    current = _path_revision(resolved)
    view = proof = None
    if current is not None and coerce_source_kind(spec.kind) is SourceKind.SPEC:
        # the parser reads the scope's captured view of the SPEC file: its revision is the one this read binds
        try:
            view = spec_file_view(lexical)
        except FileNotFoundError:
            view, current = None, None
        except SpecCaptureFailed:
            _close(selected_source)
            raise _Refusal("SOURCE_REVISION_CHANGED")
        if view is not None:
            current = view.revision
    before = current if selected_revision is None else selected_revision
    if before is None:
        _close(selected_source)
        raise _Refusal("SOURCE_NOT_FOUND")
    if current != before:
        _close(selected_source)
        raise _Refusal("SOURCE_REVISION_CHANGED")
    try:
        source = selected_source if selected_source is not None else open_source(spec)
    except SpecCaptureFailed as error:
        raise _Refusal("SOURCE_IDENTITY_MISMATCH") from error
    try:
        from xrd_tools.sources.nexus import NexusStackSource
        if type(source) is NexusStackSource:
            cursor = source.open_cursor().open()
            _close(source); source = None
            source = _CursorSource(cursor)
        actual_kind = coerce_source_kind(getattr(source, "kind", spec.kind))
        descriptor = getattr(source, "descriptor", None)
        if descriptor is not None:
            actual_kind = coerce_source_kind(descriptor.kind)
        if actual_kind is not coerce_source_kind(spec.kind) or Path(getattr(source, "path", resolved)).resolve(strict=False) != resolved:
            raise _Refusal("SOURCE_IDENTITY_MISMATCH")
        resolved_entry = descriptor.resolved_entry if descriptor is not None else spec.entry
        if resolved_entry != spec.entry or (actual_kind is SourceKind.SPEC and getattr(source, "scan_key", None) != dict(spec.options).get("scan")):
            raise _Refusal("SOURCE_IDENTITY_MISMATCH")
        if view is not None and actual_kind is SourceKind.SPEC and getattr(source, "scan_key", None):
            from xrd_tools.io.spec import spec_occurrence
            try:
                proof = spec_occurrence(lexical, source.scan_key)
            except SpecCaptureFailed:
                raise _Refusal("SOURCE_IDENTITY_MISMATCH")
        labels = tuple(
            int(value) for value in islice(iter(source.frame_indices), _MAX_TABLE_ROWS + 1)
        )
        if len(labels) > _MAX_TABLE_ROWS:
            raise _Refusal("METADATA_ROW_LIMIT_EXCEEDED")
        physical_catalog, physical_names = (
            _physical_metadata_catalog(
                source,
                labels,
                dict(spec.options).get("metadata_column_projection"),
                cancel_token=cancel_token,
            )
            if actual_kind is SourceKind.SPEC
            else (None, None)
        )
        column_values: dict[str, list[Any]] = {}
        row_count = 0
        value_floor_extra = 0
        modes: list[str] = []
        observed_states: list[Any] = []
        discovery_states: list[tuple[Path, FileRevision | None]] = []
        member_states: list[tuple[Path, FileRevision | None]] = []
        member_revisions: dict[Path, FileRevision | None] = {}
        qualified_raw: set[Path] = set()
        grouped_aliases: set[Path] = set()
        container_graph = None
        from xrd_tools.sources.point_images import PointImageSource
        if isinstance(source, _CursorSource):
            physical_names = tuple(source.provider.scan_table())
        elif isinstance(source, PointImageSource) and isinstance(source.source, NexusStackSource):
            physical_names = source.source.physical_metadata_column_names
        if isinstance(source, (_CursorSource, PointImageSource)):
            from xrd_tools.sources.execution_graph import qualify_source_execution_graph
            container_graph = qualify_source_execution_graph(
                SourceSpec(spec.uri, spec.kind, metadata_uri=spec.metadata_uri,
                    entry=spec.entry, options={key: value for key, value in spec.options.items()
                        if key not in {"point_images", "scan_point_count", "scan_point_count_path"}}),
                cancelled=None if cancel_token is None else cancel_token.is_set,
            )
            stamp = container_graph.stamp
            for state in (stamp.file, *stamp.members,
                          *(member.file for member in stamp.external_members), *stamp.dependency_files):
                path = Path(state.path)
                revision = _path_revision(path)
                if not state.matches_disk():
                    raise _Refusal("SOURCE_REVISION_CHANGED")
                member_states.append((path, revision))
                member_revisions[path.resolve(strict=False)] = revision
        if live_member is not None:
            from xrd_tools.analysis.live_scans import LiveHandoffChanged, require_snapshot
            try:
                require_snapshot(live_member, spec, source, proof, labels, container_graph)
            except LiveHandoffChanged as error:
                raise _Refusal(error.code, (str(error),)) from error
        raw_facts: list[tuple[int, str | None, int | None, FileRevision | None]] = []
        options = dict(spec.options)
        metadata_format = getattr(
            source, "metadata_format", options.get("metadata_format"),
        )
        def append_row(row: Mapping[str, Any]) -> None:
            nonlocal row_count, value_floor_extra
            for values in column_values.values():
                values.append(None)
            for key, value in row.items():
                if key not in column_values:
                    if len(column_values) + 1 >= _MAX_TABLE_COLUMNS:
                        raise _Refusal("METADATA_COLUMN_LIMIT_EXCEEDED")
                    column_values[key] = [None] * row_count + [value]
                else:
                    column_values[key][-1] = value
                if type(value) not in {int, float}:
                    text = None if value is None else str(value)
                    value_floor_extra += max(
                        0, _canonical_frame_charge(text) - 8,
                    )
            row_count += 1
            floor = len(labels) * (len(column_values) + 1) * 8 + value_floor_extra
            if len(_CANONICAL_PREFIX) + floor > _MAX_TABLE_BYTES:
                raise _Refusal("METADATA_TABLE_LIMIT_EXCEEDED")
        from xrd_tools.sources.image import ImageFileSource, TiffSeriesSource
        if type(source) is ImageFileSource:
            observed = None if metadata_format is None else read_image_metadata_observed(
                source.path, metadata_format, meta_dir=getattr(source, "meta_dir", None),
                max_input_bytes=_METADATA_INPUT_BYTES,
            )
            if observed is not None and observed.source_path is not None and (
                observed.source_revision is None or _path_revision(observed.source_path) != observed.source_revision
            ): raise _Refusal("SOURCE_REVISION_CHANGED")
            if observed is not None:
                discovery_states.extend(
                    getattr(observed, "discovery_revisions", ())
                )
            row = {} if observed is None else _metadata_row(observed.values)
            for _label in labels:
                if cancel_token is not None and cancel_token.is_set():
                    raise _Refusal("CANCELLED")
                append_row(row)
                modes.append("metadata_off" if observed is None else "same_read")
            observed_states.append(None if observed is None else (observed.source_path, observed.source_revision))
        elif type(source) is TiffSeriesSource:
            paths = tuple(Path(path) for path in source.files)
            member_states = [(path, _path_revision(path)) for path in paths]
            if any(revision is None for _path, revision in member_states):
                raise _Refusal("SOURCE_NOT_FOUND")
            member_revisions.update(member_states)
            admitted_values = tuple(options.get("admitted_motor_values", ()))
            for label in labels:
                if cancel_token is not None and cancel_token.is_set():
                    raise _Refusal("CANCELLED")
                try:
                    path = paths[label - 1]
                except (IndexError, TypeError):
                    raise _Refusal("SOURCE_IDENTITY_MISMATCH")
                observed = None if metadata_format is None else read_image_metadata_observed(
                    path, metadata_format, meta_dir=getattr(source, "meta_dir", None),
                    max_input_bytes=_METADATA_INPUT_BYTES,
                )
                if observed is not None and observed.source_path is not None and (
                    observed.source_revision is None or _path_revision(observed.source_path) != observed.source_revision
                ): raise _Refusal("SOURCE_REVISION_CHANGED")
                if observed is not None:
                    discovery_states.extend(
                        getattr(observed, "discovery_revisions", ())
                    )
                row = {} if observed is None else _metadata_row(observed.values)
                if admitted_values:
                    admitted_path, motor, value = admitted_values[label - 1]
                    if Path(admitted_path).resolve(strict=False) != path.resolve(strict=False):
                        raise _Refusal("SOURCE_IDENTITY_MISMATCH")
                    for key in tuple(row):
                        if key.casefold() == str(motor).casefold():
                            del row[key]
                    row[str(motor)] = value
                append_row(_metadata_row(row))
                modes.append("metadata_off" if observed is None else "same_read")
                observed_states.append(None if observed is None else (observed.source_path, observed.source_revision))
        elif actual_kind in {SourceKind.SPEC, SourceKind.PROCESSED_NEXUS}:
            for label in labels:
                if cancel_token is not None and cancel_token.is_set():
                    raise _Refusal("CANCELLED")
                if physical_catalog is None:
                    frame = source.frame_for(label)
                    append_row(_metadata_row(frame.metadata))
                    locator = frame.source_path
                    source_frame_index = frame.source_frame_index
                else:
                    raw_locator = getattr(source, "raw_locator_for", None)
                    if callable(raw_locator):
                        locator, source_frame_index = raw_locator(label)
                    else:
                        frame = source.frame_for(label)
                        locator = frame.source_path
                        source_frame_index = frame.source_frame_index
                modes.append("provider_only")
                observed_states.append(None)
                if locator is not None:
                    candidate = Path(locator).expanduser().resolve(strict=False)
                    if candidate in member_revisions:
                        revision = member_revisions[candidate]
                    else:
                        revision = _path_revision(candidate)
                        member_revisions[candidate] = revision
                        member_states.append((candidate, revision))
                else:
                    revision = None
                raw_facts.append(
                    (int(label), None if locator is None else str(locator),
                     source_frame_index, revision)
                )
                grouped_locators = getattr(source, "point_raw_locators", None)
                if callable(grouped_locators) and (getattr(source, "point_image_policy", None) is not None
                                                  or options.get("nexus_entry")):
                    for raw_path, _raw_index in grouped_locators(label):
                        raw_lexical = _lexical_absolute(raw_path)
                        candidate = raw_lexical.resolve(strict=False)
                        if candidate not in member_revisions:
                            member_revision = _path_revision(candidate)
                            member_revisions[candidate] = member_revision
                        if raw_lexical not in grouped_aliases:
                            member_states.append((raw_lexical, member_revisions[candidate]))
                            grouped_aliases.add(raw_lexical)
                        # Reuse the raw-container dependency owner for external/VDS shards.
                        if candidate.suffix.lower() in {".h5", ".hdf5", ".nxs", ".nexus", ".cxi"} and candidate not in qualified_raw:
                            from xrd_tools.sources.execution_graph import qualify_source_execution_graph
                            from xrd_tools.sources.descriptor import describe_container
                            native = describe_container(candidate, entry=options.get("nexus_entry") or
                                getattr(source, "_read_image_kwargs", {}).get("entry", "entry"))
                            graph = qualify_source_execution_graph(SourceSpec(raw_lexical, native.kind, entry=native.resolved_entry),
                                cancelled=None if cancel_token is None else cancel_token.is_set)
                            stamp = graph.stamp
                            for state in (stamp.file, *stamp.members,
                                *(member.file for member in stamp.external_members), *stamp.dependency_files):
                                if not state.matches_disk():
                                    raise _Refusal("SOURCE_REVISION_CHANGED")
                                member_states.append((Path(state.path), _path_revision(Path(state.path))))
                            qualified_raw.add(candidate)
        else:
            method = source.metadata_for
            try:
                accepts_cap = "max_input_bytes" in inspect.signature(method).parameters
            except (TypeError, ValueError):
                accepts_cap = False
            for label in labels:
                if cancel_token is not None and cancel_token.is_set():
                    raise _Refusal("CANCELLED")
                values = (
                    method(label, max_input_bytes=_METADATA_INPUT_BYTES)
                    if accepts_cap else method(label)
                )
                append_row(_metadata_row(values))
                modes.append("provider_only")
                observed_states.append(None)
        catalog = (
            physical_catalog
            if physical_catalog is not None
            else tuple((key, tuple(values)) for key, values in column_values.items())
        )
        post = _path_revision(resolved)
        if before != post and not (proof is not None and _occurrence_holds(proof)):
            # a SPEC file may grow after its scan (NEXT-1219-SPEC-OCCURRENCE); anything else must hold still
            raise _Refusal("SOURCE_REVISION_CHANGED")
        scanned_value = getattr(source, "scanned_axes", ())
        scanned_value = scanned_value() if callable(scanned_value) else scanned_value
        scanned = tuple(str(value) for value in (scanned_value or ()))
        source_spec_identity = (str(spec.uri), spec.kind, spec.metadata_uri,
                                spec.entry, dict(spec.options))
        dependency_revisions = _canonical_dependency_revisions(
            lexical,
            resolved,
            None if proof is not None else post,
            tuple(value for value in observed_states
                  if value is not None and value[0] is not None)
            + tuple(discovery_states)
            + tuple(member_states),
        )
        def identity(primary_before, primary_after):
            value = (
                "analysis-source-v2", source_spec_identity, str(lexical), str(resolved),
                actual_kind, resolved_entry, dict(spec.options).get("scan"), primary_before, primary_after,
                labels, catalog, scanned, tuple(modes), tuple(observed_states),
                tuple(discovery_states),
                tuple(member_states), tuple(raw_facts), dependency_revisions,
            )
            if container_graph is not None:
                value += (container_graph.stamp.as_dict(), container_graph.dataset_paths)
            return value
        source_identity = identity(before, post)
        fingerprint = _digest(source_identity)
        occurrence_fingerprint = None if proof is None else _digest(identity(proof.content, proof.content))
        receipt = AnalysisSourceReceipt(
            schema_version="analysis-source-v2", source_spec=spec,
            source_spec_digest=_digest(source_spec_identity), lexical_root=lexical,
            resolved_root=resolved, resolved_kind=actual_kind,
            resolved_entry=resolved_entry,
            resolved_scan=dict(spec.options).get("scan"), primary_state=before,
            primary_post_state=post, labels=labels, labels_digest=_digest(labels),
            catalog_digest=_digest(catalog), metadata_observation_modes=tuple(modes),
            dependency_revisions=dependency_revisions,
            source_fingerprint=fingerprint,
            spec_occurrence=proof, occurrence_fingerprint=occurrence_fingerprint,
        )
        return _Snapshot(
            source, receipt, catalog, scanned, dependency_revisions, physical_names,
        )
    except BaseException:
        _close(source)
        raise
def _terminal_fence(snapshot: _Snapshot) -> None:
    if not _receipt_fence(snapshot.receipt):
        raise _Refusal("SOURCE_REVISION_CHANGED")
def _source_spec_storage_value(spec: SourceSpec) -> tuple[Any, ...]:
    return (
        str(spec.uri), spec.kind, spec.metadata_uri, spec.entry,
        dict(spec.options),
    )
def _receipt_storage_value(receipt: AnalysisSourceReceipt) -> tuple[Any, ...]:
    return (
        receipt.schema_version,
        _source_spec_storage_value(receipt.source_spec),
        receipt.source_spec_digest,
        receipt.lexical_root,
        receipt.resolved_root,
        receipt.resolved_kind,
        receipt.resolved_entry,
        receipt.resolved_scan,
        receipt.primary_state,
        receipt.primary_post_state,
        receipt.labels,
        receipt.labels_digest,
        receipt.catalog_digest,
        receipt.metadata_observation_modes,
        receipt.dependency_revisions,
        receipt.source_fingerprint,
    )
def _table_storage_value(result: MetadataTableResult) -> tuple[Any, ...]:
    return (
        result.code, result.diagnostics,
        None if result.receipt is None else _receipt_storage_value(result.receipt),
        result.labels,
        tuple((column.name, column.kind, column.missing,
               column.numeric if column.numeric is not None else column.text)
              for column in result.columns),
        result.declared_scanned_positioner, result.selected_scanned_positioner,
        result.policy_fingerprint, result.table_fingerprint,
    )
def _canonical_dependency_revisions(
    primary_lexical: Path,
    primary_resolved: Path,
    primary_revision: FileRevision | None,
    values: tuple[tuple[Path, FileRevision | None], ...],
) -> tuple[tuple[Path, Path, FileRevision | None], ...]:
    root_lexical = _lexical_absolute(primary_lexical)
    root_resolved = root_lexical.resolve(strict=False)
    if root_resolved != primary_resolved or (primary_revision is not None
                                             and _path_revision(root_resolved) != primary_revision):
        # ``primary_revision`` None: a SPEC primary whose occurrence proof the snapshot just checked
        raise _Refusal("SOURCE_REVISION_CHANGED")
    seen: dict[Path, tuple[Path, FileRevision | None]] = {
        root_lexical: (root_resolved, primary_revision),
    }
    ordered: list[tuple[Path, Path, FileRevision | None]] = []
    for raw_path, revision in values:
        lexical = _lexical_absolute(raw_path)
        resolved = lexical.resolve(strict=False)
        observation = (resolved, revision)
        if lexical in seen:
            if seen[lexical] != observation:
                raise _Refusal("SOURCE_REVISION_CHANGED")
            continue
        if _path_revision(resolved) != revision:
            raise _Refusal("SOURCE_REVISION_CHANGED")
        seen[lexical] = observation
        ordered.append((lexical, resolved, revision))
    return tuple(ordered)
def _dependency_matches(
    lexical: Path, resolved: Path, revision: FileRevision | None,
) -> bool:
    try:
        return (
            _lexical_absolute(lexical).resolve(strict=False) == resolved
            and _path_revision(resolved) == revision
        )
    except OSError:
        return False
def _receipt_dependencies(
    receipt: AnalysisSourceReceipt,
) -> tuple[tuple[Path, Path, FileRevision | None], ...]:
    return (
        (receipt.lexical_root, receipt.resolved_root, receipt.primary_post_state),
        *receipt.dependency_revisions,
    )
def _occurrence_holds(proof, verification=None) -> bool:
    """Whether a SPEC primary's occurrence proof still holds (a line still being written after it: not yet)."""
    from xrd_tools.io.metadata import SpecOccurrenceUnsettled, spec_occurrence_holds
    try:
        return spec_occurrence_holds(proof) if verification is None else verification.holds(proof)
    except SpecOccurrenceUnsettled:
        return False


def _receipt_occurrence_is_bound(receipt: AnalysisSourceReceipt) -> bool:
    """Only the proof recorded for this primary object and SPEC key can relax its revision."""
    proof = receipt.spec_occurrence
    if proof is None:
        return True
    from xrd_tools.io.metadata import SpecOccurrence

    revision = receipt.primary_state
    return (
        type(proof) is SpecOccurrence
        and receipt.resolved_kind is SourceKind.SPEC
        and proof.key == receipt.resolved_scan == f"{proof.number}.{proof.occurrence}"
        and proof.path == str(receipt.lexical_root)
        and proof.resolved == os.path.normcase(str(receipt.resolved_root))
        and revision is not None
        and (proof.device, proof.inode) == revision[1:3]
        and type(proof.captured) is tuple
        and len(proof.captured) == 5
        and all(type(value) is int for value in proof.captured)
        and all(type(value) is int for value in
                (proof.number, proof.occurrence, proof.offset, proof.block_end, proof.rows))
        and proof.number >= 0 and proof.occurrence >= 1 and proof.rows >= 0
        and 0 <= proof.offset < proof.block_end <= proof.captured[2]
        and type(proof.header) is tuple
        and all(type(span) is tuple and len(span) == 2
                and all(type(value) is int for value in span)
                and 0 <= span[0] < span[0] + span[1] <= proof.offset for span in proof.header)
        and proof.captured[:4] == revision[1:5]
        and identity_ctime_ns(proof.captured[4]) == revision[5]
        and all(type(digest) is str and re.fullmatch(r"[0-9a-f]{64}", digest)
                for digest in (proof.header_sha256, proof.block_sha256))
    )


def _receipt_dependency_holds(
    receipt: AnalysisSourceReceipt, index: int, lexical: Path, resolved: Path, revision: FileRevision | None,
    *, verification=None,
) -> bool:
    """One receipt dependency, as the receipt's role gives it: the primary of a SPEC receipt carrying an occurrence
    proof holds when that occurrence does (the file may have grown after it; NEXT-1219-SPEC-OCCURRENCE); every
    other dependency, and every receipt without a proof, keeps its exact file revision."""
    if index == 0 and receipt.spec_occurrence is not None:
        try:  # the spelling still resolves where the receipt recorded, as every other dependency must
            resolves = _lexical_absolute(lexical).resolve(strict=False) == resolved
        except OSError:
            return False
        return resolves and _receipt_occurrence_is_bound(receipt) and _occurrence_holds(
            receipt.spec_occurrence, verification,
        )
    return _dependency_matches(lexical, resolved, revision)


def _receipt_fence(receipt: AnalysisSourceReceipt) -> bool:
    return all(_receipt_dependency_holds(receipt, index, *dependency)
               for index, dependency in enumerate(_receipt_dependencies(receipt)))
def _metadata_table_storage_value(result: MetadataTableResult) -> tuple[Any, ...]:
    return _table_storage_value(result)
#: GI-CORRECTIONS-1222 (I14): the reserved metadata-table names of a corrected result's per-frame GI facts, units in
#: the name, each with the record column it shows and that column's scale. Display only: they join the table, never a
#: frame's metadata, so no operation reads them back or writes them into another result.
_GI_TABLE_COLUMNS = (
    ("GI θ (deg)", "theta", 1.0), ("GI incidence (deg)", "incidence", 1.0), ("GI energy (eV)", "energy", 1.0),
    ("GI film αc (deg)", "film_critical_angle", 1.0), ("GI depth 1/e (nm)", "depth_1e", 1.0e9),
    ("GI footprint", "footprint", 1.0), ("GI pixels below horizon", "below_horizon", 1.0),
)


def _gi_record_catalog(snapshot: "_Snapshot", catalog) -> tuple[tuple[str, tuple[Any, ...]], ...]:
    """A processed result's verified GI correction facts as table columns, joined by frame label (a label the record
    does not hold, and a fact that does not apply, are missing, never zero); () without a record. The table's own
    processed source reads them (``gi_record``), inside the table's revision fence (the record is in the same file)."""
    receipt = snapshot.receipt
    reader = getattr(snapshot.source, "gi_record", None)
    if receipt.resolved_kind is not SourceKind.PROCESSED_NEXUS or not callable(reader):
        return ()
    from xrd_tools.io.gi_record import GIRecordError  # noqa: PLC0415
    try:
        record = reader()
    except OSError as error:  # the file the table just read no longer opens: it changed under the table
        raise _Refusal("SOURCE_REVISION_CHANGED", (str(error),)) from error
    except (GIRecordError, KeyError, ValueError, TypeError) as error:
        raise _Refusal("METADATA_GI_RECORD_INVALID", (str(error),)) from error
    if record is None:
        return ()
    taken = {name.casefold() for name, _values in catalog}
    if any(name.casefold() in taken for name, _key, _scale in _GI_TABLE_COLUMNS):
        raise _Refusal("METADATA_GI_COLUMN_COLLISION")
    rows = {int(label): index for index, label in enumerate(record.labels)}
    out = []
    for name, key, scale in _GI_TABLE_COLUMNS:
        column = record.columns[key]
        values = []
        for label in receipt.labels:
            index = rows.get(int(label))
            value = None if index is None else column[index].item()
            if value is not None and (value != value or (key == "below_horizon" and value < 0)):
                value = None  # NaN: not applicable; -1: exit angles not evaluated
            values.append(None if value is None else (int(value) if key == "below_horizon" else float(value) * scale))
        out.append((name, tuple(values)))
    return tuple(out)


def _columns(
    catalog: tuple[tuple[str, tuple[Any, ...]], ...], labels: tuple[int, ...],
    *, cancel_token: threading.Event | None = None,
) -> tuple[MetadataColumn, ...]:
    if len(catalog) + 1 > _MAX_TABLE_COLUMNS:
        raise _Refusal("METADATA_COLUMN_LIMIT_EXCEEDED")
    result: list[MetadataColumn] = []
    frame_charge = 0
    for name, values in (("frame_index", labels), *catalog):
        if cancel_token is not None and cancel_token.is_set():
            raise _Refusal("CANCELLED")
        numeric = all(
            type(value) in {int, float} and math.isfinite(float(value))
            for value in values if value is not None
        )
        if numeric:
            array = _missing_numeric_array(len(values))
            for index, value in enumerate(values):
                if value is not None:
                    array[index] = float(value)
            array.flags.writeable = False
            identity = (name, "numeric", "nan", array)
            column = MetadataColumn(
                name, "numeric", "nan", array, None,
                _canonical_charge(identity, allow_missing=True),
            )
        else:
            text = tuple(None if value is None else str(value) for value in values)
            identity = (name, "text", "none", text)
            column = MetadataColumn(
                name, "text", "none", None, text, _canonical_charge(identity),
            )
        frame_charge += _canonical_frame_charge(identity, allow_missing=True)
        if len(_CANONICAL_PREFIX) + frame_charge > _MAX_TABLE_BYTES:
            raise _Refusal("METADATA_TABLE_LIMIT_EXCEEDED")
        result.append(column)
    return tuple(result)


def scan_frame_rows(table: Mapping[str, Any]) -> dict[int, int]:
    """Align streamed ROI labels to rows of an assembled scan table.

    Without frame labels, rows are positional through the longest column.
    Finite labels round to integers; the last duplicate owns the row.
    """
    labels = table.get("frame_index")
    if labels is None:
        count = max((len(np.atleast_1d(value)) for value in table.values()), default=0)
        return {index: index for index in range(count)}
    return {int(round(value)): row for row, value in enumerate(np.asarray(labels, dtype=float))
            if np.isfinite(value)}


def scan_table_columns(table: Mapping[str, Any]) -> list[str]:
    """CSV columns in table order, including scalar, text and all-missing values."""
    return [name for name, values in table.items()
            if np.atleast_1d(np.asarray(values, dtype=object)).ndim == 1]


def write_scan_table_csv(table: Mapping[str, Any], path: str | Path) -> None:
    """Stream an assembled scan table to CSV, padding ragged rows with blanks.

    Multidimensional values are omitted. File errors propagate to the caller.
    """
    import csv

    columns = scan_table_columns(table)
    arrays = {name: np.atleast_1d(table[name]) for name in columns}
    count = max((len(values) for values in arrays.values()), default=0)
    with open(path, "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in range(count):
            writer.writerow([arrays[name][row] if row < len(arrays[name]) else ""
                             for name in columns])


def numeric_scan_columns(table: Mapping[str, np.ndarray]) -> list[str]:
    """Plottable scan columns: one-dimensional numeric, with finite values."""
    return [name for name, values in table.items()
            if (array := np.asarray(values)).ndim == 1
            and array.dtype.kind in "fiu" and np.any(np.isfinite(array))]


def scan_plot_defaults(
    table: Mapping[str, np.ndarray], positioner_names=(), *, x: str | None = None,
) -> tuple[str | None, str | None]:
    """Choose a varying declared motor and an intensity-like counter.

    Motor ties retain declaration order; counters are matched case-insensitively.
    Frame index is the fallback. ROI columns are never selected as default Y.
    An explicit X retains authority, including the runner's nonnumeric refusal.
    """
    columns = numeric_scan_columns(table)
    if x is None:
        spread = 0.0
        for name in positioner_names:
            if name not in columns:
                continue
            values = np.asarray(table[name], dtype=float)
            values = values[np.isfinite(values)]
            variation = float(np.max(values) - np.min(values))
            if variation > spread:
                spread, x = variation, name
        if x is None:
            x = "frame_index" if "frame_index" in columns else next(iter(columns), None)
    by_lower = {name.lower(): name for name in columns}
    y = next((by_lower[name] for name in ("photod", "bs", "mon", "i2", "i1", "i0")
              if name in by_lower and by_lower[name] != x), None)
    if y is None and "frame_index" in columns and x != "frame_index":
        y = "frame_index"
    return x, y


def run_metadata_table(
    plan: MetadataTablePlan, *, cancel_token: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    live_member=None,
) -> MetadataTableResult:
    """One metadata table. A SPEC file is read as one captured view (``spec_capture_scope``; an enclosing
    preparation's scope is shared, so its members and UB read each file once; NEXT-1219-SPEC-OCCURRENCE)."""
    from xrd_tools.io.spec import spec_capture_scope
    with spec_capture_scope():
        return _run_metadata_table(plan, cancel_token=cancel_token, progress_callback=progress_callback,
                                   live_member=live_member)


def _run_metadata_table(
    plan: MetadataTablePlan, *, cancel_token: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    live_member=None,
) -> MetadataTableResult:
    if not _valid_cancel(cancel_token):
        return MetadataTableResult(AnalysisDisposition.REFUSED, "INVALID_CANCEL_TOKEN")
    if cancel_token is not None and cancel_token.is_set():
        return MetadataTableResult(AnalysisDisposition.CANCELLED, "CANCELLED")
    snapshot = None
    selected_source = None
    try:
        spec, candidates, selection_code, selected_source, selected_revision = _select(plan)
        if selection_code is not None:
            return MetadataTableResult(AnalysisDisposition.REFUSED, selection_code,
                                       candidates=candidates)
        assert spec is not None
        handoff, selected_source = selected_source, None
        snapshot = _snapshot(
            spec, cancel_token=cancel_token, selected_source=handoff,
            selected_revision=selected_revision, live_member=live_member,
        )
        if cancel_token is not None and cancel_token.is_set():
            return MetadataTableResult(AnalysisDisposition.CANCELLED, "CANCELLED")
        columns = _columns(
            snapshot.catalog + _gi_record_catalog(snapshot, snapshot.catalog),
            snapshot.receipt.labels, cancel_token=cancel_token,
        )
        declared = snapshot.scanned[0] if snapshot.scanned else None
        numeric = {column.name: column.numeric for column in columns
                   if column.numeric is not None}
        selected, _ = scan_plot_defaults(numeric, snapshot.scanned)
        if selected not in snapshot.scanned:
            selected = None
        policy = _digest(("metadata-table-v1", _MAX_TABLE_ROWS, _MAX_TABLE_COLUMNS,
                          _MAX_TABLE_BYTES))
        table_fp = _table_fingerprint(snapshot.receipt.source_fingerprint, declared, selected, columns)
        provisional = MetadataTableResult(
            AnalysisDisposition.COMPLETED, "OK", receipt=snapshot.receipt,
            labels=snapshot.receipt.labels, columns=columns,
            declared_scanned_positioner=declared,
            selected_scanned_positioner=selected, policy_fingerprint=policy,
            table_fingerprint=table_fp, physical_column_names=snapshot.physical_names,
        )
        charge = _canonical_charge(
            _table_storage_value(provisional), allow_missing=True,
        )
        if charge > _MAX_TABLE_BYTES:
            raise _Refusal("METADATA_TABLE_LIMIT_EXCEEDED")
        _notify(progress_callback, len(columns), len(columns))
        if cancel_token is not None and cancel_token.is_set():
            return MetadataTableResult(AnalysisDisposition.CANCELLED, "CANCELLED")
        _terminal_fence(snapshot)
        return MetadataTableResult(**{
            field.name: (charge if field.name == "storage_bytes" else getattr(provisional, field.name))
            for field in provisional.__dataclass_fields__.values()
        })
    except _Refusal as error:
        if error.code == "CANCELLED":
            return MetadataTableResult(AnalysisDisposition.CANCELLED, "CANCELLED")
        return MetadataTableResult(AnalysisDisposition.REFUSED, error.code,
                                   diagnostics=error.diagnostics)
    finally:
        _close(selected_source)
        if snapshot is not None:
            _close(snapshot.source)
def _table_fingerprint(source_fingerprint: str, declared, selected, columns) -> str:
    return _digest((source_fingerprint, declared, selected,
                    tuple((c.name, c.kind, c.numeric if c.numeric is not None else c.text)
                          for c in columns)), allow_missing=True)


def _matching_metadata_occurrence(
    receipt: AnalysisSourceReceipt, table_fingerprint: str, table: "MetadataTableResult",
):
    """True for an exact match, False for a mismatch, or the admitted SPEC occurrence awaiting a live check."""
    if type(table) is not MetadataTableResult or table.disposition is not AnalysisDisposition.COMPLETED:
        return False
    current = table.receipt
    if (type(current) is not AnalysisSourceReceipt or table.labels != receipt.labels
            or not _receipt_occurrence_is_bound(receipt) or not _receipt_occurrence_is_bound(current)):
        return False
    if current == receipt and table.table_fingerprint == table_fingerprint:
        return True
    if (receipt.spec_occurrence is not None and current.spec_occurrence is not None
            and receipt.occurrence_fingerprint is not None
            and current.occurrence_fingerprint == receipt.occurrence_fingerprint
            and _table_fingerprint(receipt.source_fingerprint, table.declared_scanned_positioner,
                                   table.selected_scanned_positioner, table.columns) == table_fingerprint):
        return receipt.spec_occurrence
    return False


def metadata_table_answers(
    receipt: AnalysisSourceReceipt, table_fingerprint: str, table: MetadataTableResult,
) -> bool:
    """Does this table answer the exact admitted receipt, with the SPEC occurrence exception?"""
    match = _matching_metadata_occurrence(receipt, table_fingerprint, table)
    return match if type(match) is bool else _occurrence_holds(match)


def metadata_tables_answer(tables) -> bool:
    """Compare a group of current tables and share the one live observation for each SPEC file."""
    from xrd_tools.io.metadata import SpecOccurrenceVerification

    matches = tuple(_matching_metadata_occurrence(*values) for values in tables)
    if any(match is False for match in matches):
        return False
    proofs = tuple(match for match in matches if match is not True)
    verification = SpecOccurrenceVerification(proofs)
    return all(_occurrence_holds(proof, verification) for proof in proofs)


def run_metadata_table_requalification(
    plan: MetadataTableRequalificationPlan, *,
    cancel_token: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> MetadataTableRequalificationResult:
    if type(plan) is not MetadataTableRequalificationPlan:
        return MetadataTableRequalificationResult(
            AnalysisDisposition.REFUSED, "INVALID_REQUALIFICATION_PLAN"
        )
    return run_metadata_table_group_requalification(
        (plan,), cancel_token=cancel_token, progress_callback=progress_callback,
    )


def run_metadata_table_group_requalification(
    plans: tuple[MetadataTableRequalificationPlan, ...], *,
    cancel_token: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> MetadataTableRequalificationResult:
    """Keep both custody sweeps while sharing live SPEC verification within each sweep."""
    from xrd_tools.io.metadata import SpecOccurrenceVerification

    if not _valid_cancel(cancel_token):
        return MetadataTableRequalificationResult(
            AnalysisDisposition.REFUSED, "INVALID_CANCEL_TOKEN"
        )
    if any(plan.receipt.schema_version != "analysis-source-v2" for plan in plans):
        return MetadataTableRequalificationResult(
            AnalysisDisposition.REFUSED, "SOURCE_IDENTITY_MISMATCH"
        )
    if any(not _receipt_occurrence_is_bound(plan.receipt) for plan in plans):
        return MetadataTableRequalificationResult(
            AnalysisDisposition.REFUSED, "SOURCE_REVISION_CHANGED"
        )
    dependencies = tuple((plan.receipt, index, dependency)
                         for plan in plans
                         for index, dependency in enumerate(_receipt_dependencies(plan.receipt)))
    proofs = tuple(plan.receipt.spec_occurrence for plan in plans if plan.receipt.spec_occurrence is not None)
    total = 2 * len(dependencies)
    completed = 0
    cancelled = None if cancel_token is None else cancel_token.is_set
    try:
        for _sweep in range(2):
            verification = SpecOccurrenceVerification(proofs, cancelled=cancelled)
            for receipt, index, dependency in dependencies:
                if cancelled is not None and cancelled():
                    raise InterruptedError
                if not _receipt_dependency_holds(receipt, index, *dependency, verification=verification):
                    return MetadataTableRequalificationResult(
                        AnalysisDisposition.REFUSED, "SOURCE_REVISION_CHANGED"
                    )
                completed += 1
                _notify(progress_callback, completed, total)
        if cancelled is not None and cancelled():
            raise InterruptedError
    except InterruptedError:
        return MetadataTableRequalificationResult(
            AnalysisDisposition.CANCELLED, "CANCELLED"
        )
    return MetadataTableRequalificationResult(
        AnalysisDisposition.COMPLETED, "OK", plans[-1].receipt, plans[-1].table_fingerprint,
    )


def _numeric_column(table: MetadataTableResult, name: str) -> np.ndarray:
    matches = [column for column in table.columns if column.name == name]
    if len(matches) != 1 or matches[0].kind != "numeric" or matches[0].numeric is None:
        raise _Refusal("SCAN_PLOT_NONNUMERIC_COLUMN")
    return matches[0].numeric


def metadata_table_physical_names(table: MetadataTableResult) -> tuple[str, ...] | None:
    """Ordered per-frame names, with duplicates preserved before projection.

    A SPEC table without its read's physical catalog is unknown. Other sources
    without a separate catalog use the table's own column names.
    """
    if table.physical_column_names is not None:
        return table.physical_column_names
    if table.receipt is not None and table.receipt.resolved_kind is SourceKind.SPEC:
        return None
    return tuple(column.name for column in table.columns)


def metadata_table_from_frames(frames) -> MetadataTableResult:
    """RUN-METADATA-IN-MEMORY: the metadata table of frames whose metadata is already in memory, as (label, metadata)
    pairs (a Run's published frame records), without reading any file. Each row is read as a processed result's table
    reads a frame back (``_metadata_row``), in label order with columns in first-seen order, under the same row, column
    and size limits. The table has no source receipt, so nothing requalifies it against a source or adopts it as a
    source's table; a refusal is a REFUSED result naming its code."""
    try:
        ordered = sorted(((int(label), metadata) for label, metadata in frames), key=lambda pair: pair[0])
        labels = tuple(label for label, _metadata in ordered)
        if len(labels) > _MAX_TABLE_ROWS:
            raise _Refusal("METADATA_ROW_LIMIT_EXCEEDED")
        if len(set(labels)) != len(labels):
            raise _Refusal("INVALID_CANONICAL_VALUE")
        column_values: dict[str, list[Any]] = {}
        for count, (_label, metadata) in enumerate(ordered):
            for values in column_values.values():
                values.append(None)
            for key, value in _metadata_row(metadata).items():
                if key in column_values:
                    column_values[key][-1] = value
                else:
                    column_values[key] = [None] * count + [value]
        columns = _columns(tuple((key, tuple(values)) for key, values in column_values.items()), labels)
        provisional = MetadataTableResult(
            AnalysisDisposition.COMPLETED, "OK", labels=labels, columns=columns,
            policy_fingerprint=_digest(("metadata-table-v1", _MAX_TABLE_ROWS, _MAX_TABLE_COLUMNS, _MAX_TABLE_BYTES)),
            table_fingerprint=_table_fingerprint(_digest(("frame-records-v1", labels)), None, None, columns),
        )
        charge = _canonical_charge(_table_storage_value(provisional), allow_missing=True)
        if charge > _MAX_TABLE_BYTES:
            raise _Refusal("METADATA_TABLE_LIMIT_EXCEEDED")
        return MetadataTableResult(**{
            field.name: (charge if field.name == "storage_bytes" else getattr(provisional, field.name))
            for field in provisional.__dataclass_fields__.values()
        })
    except _Refusal as error:
        return MetadataTableResult(AnalysisDisposition.REFUSED, error.code, diagnostics=error.diagnostics)


def metadata_table_from_frame_views(frames) -> MetadataTableResult:
    """Build a metadata table from (label, frame view) pairs already in memory."""
    return metadata_table_from_frames(tuple((label, view.metadata_raw) for label, view in frames))


def metadata_plot_columns(
    table: MetadataTableResult, selected_labels: tuple[int, ...] | None = None,
) -> Mapping[str, np.ndarray]:
    """Detach displayed metadata rows for plotting/CSV without changing source receipts.

    Selection is by original frame label in the requested order, including repeats.
    Text columns stay available to CSV; numeric selectors retain their existing policy.
    """
    if table.disposition is not AnalysisDisposition.COMPLETED:
        raise ValueError("completed metadata table required")
    positions = {label: index for index, label in enumerate(table.labels)}
    labels = table.labels if selected_labels is None else selected_labels
    rows = [positions[label] for label in labels]
    columns = {}
    for column in table.columns:
        values = column.numeric if column.numeric is not None else column.text
        if values is None:
            continue
        array = np.array([values[index] for index in rows],
                         dtype=float if column.numeric is not None else object)
        array.flags.writeable = False
        columns[column.name] = array
    return MappingProxyType(columns)


def run_scan_plot(
    plan: ScanPlotPlan, table: MetadataTableResult, *, roi_result: RoiScanResult | None = None,
    cancel_token: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ScanPlotResult:
    if not _valid_cancel(cancel_token):
        return ScanPlotResult(AnalysisDisposition.REFUSED, "INVALID_CANCEL_TOKEN")
    if table.disposition is not AnalysisDisposition.COMPLETED:
        return ScanPlotResult(AnalysisDisposition.REFUSED, "METADATA_TABLE_REQUIRED")
    if cancel_token is not None and cancel_token.is_set():
        return ScanPlotResult(AnalysisDisposition.CANCELLED, "CANCELLED")
    try:
        names = {column.name for column in table.columns}
        x_name = plan.x or table.selected_scanned_positioner or "frame_index"
        x = _numeric_column(table, x_name)
        _, default_y = scan_plot_defaults(
            {column.name: column.numeric for column in table.columns
             if column.numeric is not None}, x=x_name)
        requested = plan.y or (() if default_y is None else (default_y,))
        if not requested:
            raise _Refusal("SCAN_PLOT_Y_REQUIRED")
        if len(requested) > _MAX_PLOT_TRACES:
            raise _Refusal("SCAN_PLOT_TRACE_LIMIT_EXCEEDED")
        trace_names: list[str] = []
        origins: list[str] = []
        identities: list[str] = []
        traces: list[np.ndarray] = []
        roi_by_name = {} if roi_result is None else {
            name: values for name, values in zip(roi_result.signal_names, roi_result.signal_values)
        }
        if roi_result is not None and (
            roi_result.disposition is not AnalysisDisposition.COMPLETED
            or roi_result.table_fingerprint != table.table_fingerprint
            or table.receipt is None or roi_result.receipt is None
            or roi_result.receipt.source_fingerprint
            != table.receipt.source_fingerprint
            or roi_result.requested_labels != table.labels
            or roi_result.completed_labels != table.labels
        ):
            raise _Refusal("ROI_IDENTITY_MISMATCH")
        for requested_name in requested:
            if cancel_token is not None and cancel_token.is_set():
                return ScanPlotResult(AnalysisDisposition.CANCELLED, "CANCELLED")
            choices: list[tuple[str, np.ndarray]] = []
            if requested_name in names:
                choices.append(("metadata", _numeric_column(table, requested_name)))
            if requested_name in roi_by_name:
                choices.append(("derived_roi", roi_by_name[requested_name]))
            if not choices:
                raise _Refusal("SCAN_PLOT_COLUMN_NOT_FOUND")
            for origin, values in choices:
                if len(trace_names) == _MAX_PLOT_TRACES:
                    raise _Refusal("SCAN_PLOT_TRACE_LIMIT_EXCEEDED")
                if np.asarray(values).size != x.size:
                    raise _Refusal("ROI_IDENTITY_MISMATCH")
                display = requested_name
                suffix = 2
                while display in trace_names:
                    display = f"{requested_name}_{suffix}"; suffix += 1
                trace_names.append(display); origins.append(origin); identities.append(requested_name)
                traces.append(np.asarray(values, dtype=float))
        divisor = None if plan.normalization is None else _numeric_column(table, plan.normalization)
        bad = None if divisor is None else (~np.isfinite(divisor) | (divisor == 0))
        invalid = 0 if bad is None else int(np.count_nonzero(bad))
        published: list[np.ndarray] = []
        for values in traces:
            current = np.array(values, dtype="<f8", copy=True)
            if bad is not None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    current = current / divisor
                current[bad] = np.nan
            published.append(_owned_missing(current))
        x_out = _owned(x, dtype="<f8")
        identity = (table.table_fingerprint,
                    None if roi_result is None else roi_result.result_fingerprint,
                    x_name, tuple(trace_names), tuple(origins), tuple(identities),
                    x_out, tuple(published), plan.normalization, invalid)
        charge = _canonical_charge(identity, allow_missing=True)
        if charge > _MAX_PLOT_BYTES:
            raise _Refusal("SCAN_PLOT_LIMIT_EXCEEDED")
        _notify(progress_callback, len(published), len(published))
        if cancel_token is not None and cancel_token.is_set():
            return ScanPlotResult(AnalysisDisposition.CANCELLED, "CANCELLED")
        return ScanPlotResult(
            AnalysisDisposition.COMPLETED, "OK", table_fingerprint=table.table_fingerprint,
            roi_fingerprint=None if roi_result is None else roi_result.result_fingerprint,
            x_name=x_name, x=x_out, trace_names=tuple(trace_names),
            trace_origins=tuple(origins), original_identities=tuple(identities),
            traces=tuple(published), normalization=plan.normalization,
            normalization_invalid_count=invalid,
            policy_fingerprint=_digest(("scan-plot-v1",)), storage_bytes=charge,
        )
    except _Refusal as error:
        return ScanPlotResult(AnalysisDisposition.REFUSED, error.code)
def _source_close_note(cleanup: BaseException) -> str:
    try:
        message = str(cleanup)
    except BaseException:
        message = "exception message unavailable"
    kind = type(cleanup)
    return (
        "source close also failed: "
        f"{kind.__module__}.{kind.__qualname__}: {message[:4096]}"
    )


def _lease_refusal(refusal: _Refusal) -> AnalysisSourceLeaseRefused:
    converted = AnalysisSourceLeaseRefused(refusal.code)
    for note in getattr(refusal, "__notes__", ()):
        try:
            converted.add_note(note)
        except BaseException:
            pass
    return converted


def _requalify(receipt: AnalysisSourceReceipt) -> _Snapshot:
    from xrd_tools.io.spec import spec_capture_scope
    with spec_capture_scope():  # the reopened source reads one view; it keeps what it read after the scope
        snapshot = _snapshot(receipt.source_spec)
    bound = _receipt_occurrence_is_bound(receipt) and _receipt_occurrence_is_bound(snapshot.receipt)
    if (bound and receipt.spec_occurrence is not None and snapshot.receipt.spec_occurrence is not None
            and receipt.occurrence_fingerprint is not None
            and snapshot.receipt.occurrence_fingerprint == receipt.occurrence_fingerprint
            and _occurrence_holds(receipt.spec_occurrence)):
        return snapshot  # the same scan occurrence and everything else exact (NEXT-1219-SPEC-OCCURRENCE)
    exact_fields = (
        "schema_version", "source_spec_digest", "lexical_root", "resolved_root",
        "resolved_kind", "resolved_entry", "resolved_scan", "primary_state",
        "primary_post_state", "labels", "labels_digest", "catalog_digest",
        "metadata_observation_modes", "dependency_revisions", "source_fingerprint",
    )
    if not bound or any(
        getattr(snapshot.receipt, name) != getattr(receipt, name)
        for name in exact_fields
    ):
        refusal = _Refusal("SOURCE_IDENTITY_MISMATCH")
        try:
            _close(snapshot.source)
        except BaseException as cleanup:
            refusal.add_note(_source_close_note(cleanup))
        raise refusal
    return snapshot
@contextmanager
def requalified_analysis_source(
    receipt: AnalysisSourceReceipt, *,
    cancel_token: threading.Event | None = None,
):
    """Yield one exact reopened source under before/after revision fences.

    The source handle is closed exactly once.  A body exception remains the
    primary outcome; terminal fencing is applied only when the body returns
    normally, so cleanup never disguises a scientific failure.
    """
    if type(receipt) is not AnalysisSourceReceipt:
        raise TypeError("source lease requires an exact AnalysisSourceReceipt")
    if not _valid_cancel(cancel_token):
        raise TypeError("source lease requires a threading.Event cancellation token")
    if cancel_token is not None and cancel_token.is_set():
        raise AnalysisSourceLeaseRefused("CANCELLED")
    snapshot = None
    primary: BaseException | None = None
    try:
        try:
            snapshot = _requalify(receipt)
        except _Refusal as error:
            raise _lease_refusal(error) from None
        if cancel_token is not None and cancel_token.is_set():
            raise AnalysisSourceLeaseRefused("CANCELLED")
        try:
            yield snapshot.source
        except BaseException:
            raise
        else:
            if cancel_token is not None and cancel_token.is_set():
                raise AnalysisSourceLeaseRefused("CANCELLED")
            try:
                _terminal_fence(snapshot)
            except _Refusal as error:
                raise _lease_refusal(error) from None
    except BaseException as error:
        primary = error
        raise
    finally:
        if snapshot is not None:
            try:
                _close(snapshot.source)
            except BaseException as cleanup:
                if primary is None:
                    raise
                try:
                    primary.add_note(_source_close_note(cleanup))
                except BaseException:
                    pass
class _RoiSourceView:
    def __init__(self, source: Any, labels: tuple[int, ...]):
        self._source = source
        self._labels = labels
        self.capabilities = source.capabilities
    @property
    def frame_indices(self) -> list[int]:
        return list(self._labels)
    def load_frame(self, label: int) -> np.ndarray:
        return self._source.load_frame(label)
    def iter_chunks(self, chunk_size: int):
        for start in range(0, len(self._labels), chunk_size):
            labels = self._labels[start:start + chunk_size]
            yield np.stack([self.load_frame(label) for label in labels]), list(labels)
def run_roi_preview(
    plan: RoiPreviewPlan, *, cancel_token: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> RoiPreviewResult:
    if not _valid_cancel(cancel_token):
        return RoiPreviewResult(AnalysisDisposition.REFUSED, "INVALID_CANCEL_TOKEN")
    if cancel_token is not None and cancel_token.is_set():
        return RoiPreviewResult(AnalysisDisposition.CANCELLED, "CANCELLED")
    snapshot = None
    try:
        snapshot = _requalify(plan.receipt)
        if snapshot.receipt.labels != plan.labels or plan.label not in plan.labels:
            raise _Refusal("SOURCE_IDENTITY_MISMATCH")
        try:
            image = np.asarray(snapshot.source.load_frame(plan.label))
        except Exception:
            raise _Refusal("ROI_RAW_UNAVAILABLE")
        if cancel_token is not None and cancel_token.is_set(): return RoiPreviewResult(AnalysisDisposition.CANCELLED, "CANCELLED")
        if image.ndim != 2:
            raise _Refusal("ROI_RAW_SHAPE_INVALID")
        identity_prefix = (plan.table_fingerprint, plan.receipt.source_fingerprint,
                           plan.labels, plan.label)
        charge = _canonical_charge((*identity_prefix, image), allow_missing=True)
        if charge > _MAX_PREVIEW_BYTES:
            raise _Refusal("ROI_PREVIEW_LIMIT_EXCEEDED")
        output = _owned(image)
        identity = (*identity_prefix, output)
        _notify(progress_callback, 1, 1)
        if cancel_token is not None and cancel_token.is_set():
            return RoiPreviewResult(AnalysisDisposition.CANCELLED, "CANCELLED")
        _terminal_fence(snapshot)
        return RoiPreviewResult(
            AnalysisDisposition.COMPLETED, "OK", receipt=plan.receipt,
            table_fingerprint=plan.table_fingerprint, labels=plan.labels,
            label=plan.label, image=output,
            policy_fingerprint=_digest(("roi-preview-v1",)),
            result_fingerprint=_digest(identity, allow_missing=True), storage_bytes=charge,
        )
    except _Refusal as error:
        return RoiPreviewResult(AnalysisDisposition.REFUSED, error.code)
    finally:
        if snapshot is not None:
            _close(snapshot.source)
def run_roi_scan(
    plan: RoiScanPlan, *, cancel_token: threading.Event | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> RoiScanResult:
    if not _valid_cancel(cancel_token):
        return RoiScanResult(AnalysisDisposition.REFUSED, "INVALID_CANCEL_TOKEN")
    if not 1 <= len(plan.signals) <= 5:
        return RoiScanResult(AnalysisDisposition.REFUSED, "ROI_SIGNAL_COUNT_INVALID")
    if cancel_token is not None and cancel_token.is_set():
        return RoiScanResult(AnalysisDisposition.CANCELLED, "CANCELLED")
    snapshot = None
    try:
        snapshot = _requalify(plan.receipt)
        if snapshot.receipt.labels != plan.labels:
            raise _Refusal("SOURCE_IDENTITY_MISMATCH")
        requested = plan.labels if plan.selected_labels is None else plan.selected_labels
        selected = set(requested)
        if (
            len(requested) > len(plan.labels)
            or len(selected) != len(requested)
            or tuple(label for label in plan.labels if label in selected) != requested
        ):
            raise _Refusal("SOURCE_IDENTITY_MISMATCH")
        def progress(done, total):
            _notify(progress_callback, done, total)
        payload = run_roi_signals(
            plan.signals, _RoiSourceView(snapshot.source, tuple(requested)), mask=plan.mask,
            mask_saturation=plan.mask_saturation, frame_indices=requested,
            on_progress=progress,
            should_cancel=None if cancel_token is None else cancel_token.is_set,
        ).payload
        completed = tuple(int(value) for value in payload.frames)
        names = tuple(payload.series)
        values = tuple(_owned_missing(payload.series[name]) for name in names)
        counts = tuple(_owned(payload.valid_counts[name]) for name in names)
        no_raw = tuple(int(value) for value in payload.diagnostics["no_raw_frames"])
        diagnostics: list[str] = []
        if no_raw and len(no_raw) == len(completed):
            diagnostics.append("ROI_RAW_UNAVAILABLE_ALL")
        if payload.diagnostics.get("mask_resolution_attempted") and not payload.diagnostics.get("mask_resolved"):
            diagnostics.append("ROI_INVALID_MASK_IGNORED")
        cancelled = bool(payload.diagnostics["cancelled"] or (cancel_token is not None and cancel_token.is_set()))
        identity = (plan.table_fingerprint, plan.receipt.source_fingerprint,
                    requested, completed, names, values, counts, no_raw,
                    tuple(diagnostics))
        charge = _canonical_charge(identity, allow_missing=True)
        if charge > _MAX_ROI_BYTES:
            raise _Refusal("ROI_RESULT_LIMIT_EXCEEDED")
        _terminal_fence(snapshot)
        disposition = AnalysisDisposition.CANCELLED if cancelled else AnalysisDisposition.COMPLETED
        code = "CANCELLED" if cancelled else "OK"
        return RoiScanResult(
            disposition, code, tuple(diagnostics), plan.receipt,
            plan.table_fingerprint, tuple(requested), completed, names, values,
            counts, no_raw, _digest(("roi-scan-v1",)),
            _digest(identity, allow_missing=True), charge,
        )
    except _Refusal as error:
        return RoiScanResult(AnalysisDisposition.REFUSED, error.code)
    finally:
        if snapshot is not None:
            _close(snapshot.source)
