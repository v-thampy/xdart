"""Scientific selections shared by fit hosts and exported notebook recipes.

Selections keep native bin centres and linear intensity. No display Log, colour
map, current GUI source, or guessed uncertainty enters a fit.
"""
from collections import OrderedDict
from dataclasses import replace
import json
import threading
import numpy as np

from xrd_tools.analysis.fit_snapshot import FitAxis, FitInputKey, FitInputSnapshot
from xrd_tools.core.containers import convert_radial_axis


def phase_fit_snapshot(snapshot: FitInputSnapshot) -> FitInputSnapshot:
    selection = dict(snapshot.key.selection)
    if len(snapshot.axes) != 1 or selection.get('meaning', 'radial') != 'radial':
        raise ValueError('PHASE_RADIAL_INTENSITY_REQUIRED: phase fitting needs radial intensity')
    if snapshot.wavelength_angstrom is None:
        raise ValueError('PHASE_WAVELENGTH_REQUIRED: the result has no recorded wavelength')
    axis = snapshot.axes[0]
    if axis.unit in {'A^-1', 'Å⁻¹', 'q_A^-1', '1/angstrom'}:
        q = axis.values
    elif axis.unit in {'2th_deg', '2th_rad'}:
        q = convert_radial_axis(axis.values, axis.unit, 'q_A^-1', snapshot.wavelength_angstrom)
    else:
        raise ValueError('PHASE_RADIAL_INTENSITY_REQUIRED: unsupported radial coordinate')
    return replace(snapshot, axes=(FitAxis('q', 'q_A^-1', q),))


def stitch_fit_snapshot(payload, key: FitInputKey, *, coordinate='Q', phase=False, diagnostic='Intensity'):
    from xrd_tools.io.analysis_artifact import AnalysisArtifactKind
    if diagnostic != 'Intensity':
        raise ValueError('FIT_INTENSITY_REQUIRED: coverage and normalization are diagnostics')
    cut = dict(payload.gi).get(coordinate)
    pattern = cut or (payload.profile if payload.kind is AnalysisArtifactKind.STITCH_2D else payload)
    (name, axis), = pattern.axes
    unit = dict(pattern.axis_units if cut is not None or pattern is not payload else payload.inspection.axis_units)[name]
    meaning = coordinate if cut is not None else 'radial'
    target = {'Q': 'q_A^-1', '2theta': '2th_deg'}.get(coordinate)
    if target is not None and unit != target:
        if payload.wavelength_A is None:
            raise ValueError('FIT_WAVELENGTH_REQUIRED: radial conversion needs the recorded wavelength')
        axis = convert_radial_axis(axis, unit, target, payload.wavelength_A)
        unit = target
    selection = dict(key.selection)
    selection.update(coordinate=coordinate, diagnostic=diagnostic, meaning=meaning)
    key = replace(key, selection=tuple(sorted(selection.items())))
    snapshot = FitInputSnapshot(key, (FitAxis(coordinate, unit or '', axis),), pattern.intensity,
                               wavelength_angstrom=payload.wavelength_A, sigma=pattern.sigma)
    return phase_fit_snapshot(snapshot) if phase else snapshot


def _rsm_frame(payload):
    from xrd_tools.rsm.coordinate_frame import rsm_coordinate_frame_from_axes
    return rsm_coordinate_frame_from_axes(tuple(n for n, _ in payload.axes),
                                          tuple(u for _, u in payload.inspection.axis_units))


def _rsm_volume(payload):
    from xrd_tools.rsm.volume import RSMVolume
    return RSMVolume.from_axes(_rsm_frame(payload), payload.axes, payload.intensity)


def rsm_lineout_snapshot(payload, key, *, axis, centre, width):
    """A native lineout along ``axis`` with its metric column (``rsm_reciprocal_metric``)."""
    from xrd_tools.rsm.lineout import axis_lineouts
    cut = axis_lineouts(_rsm_volume(payload), centre, width, axes=(axis,))[axis]
    names = tuple(n for n, _ in payload.axes)
    matrix, reason = rsm_reciprocal_metric(payload)
    return FitInputSnapshot(key, (FitAxis(axis, cut.unit or 'r.l.u.', cut.coordinates),), cut.intensity,
                            cut.available, reciprocal_transform=None if matrix is None else
                            matrix[:, [names.index(axis)]], reciprocal_reason=reason)


def _plane_index(values, coordinate) -> int:
    """The nearest bin to ``coordinate``, which must lie on the recorded axis (within half an edge step)."""
    values = np.asarray(values, dtype=float)
    try:
        coordinate = float(coordinate)
    except (TypeError, ValueError):
        raise ValueError(f'FIT_SLICE_INDEX_INVALID: {coordinate!r} is no coordinate') from None
    low, high = float(np.min(values)), float(np.max(values))
    step = float(np.median(np.abs(np.diff(values)))) if values.size > 1 else 0.0
    if not np.isfinite(coordinate) or not low - step / 2 <= coordinate <= high + step / 2:
        raise ValueError(f'FIT_SLICE_INDEX_INVALID: {coordinate:g} lies beyond the recorded axis '
                         f'({low:g} to {high:g})')
    return int(np.argmin(np.abs(values - coordinate)))


def rsm_region_snapshot(payload, key, *, bounds, plane=None, index=None, coordinate=None, mean=False):
    """A native box, or a native axis plane cropped by the same box, with its axes' metric columns. No volume copy.
    The plane is ``index`` on ``plane``, or the bin nearest ``coordinate`` (a recipe replays the plane it fitted by
    its coordinate, so another result's grid takes its own nearest plane). With ``mean``, the map is instead the
    finite mean along ``plane`` over its bins within ``bounds`` (RSM-FIT-WINDOWS-UI-1229 E4: the RSM page's Mean over
    range, by coordinate, so each grid averages its own bins in that range); a mean takes no index or coordinate."""
    if mean:
        if plane is None or index is not None or coordinate is not None:
            raise ValueError('FIT_SLICE_INDEX_INVALID: a mean map names its plane normal and takes no slice index or '
                             'coordinate')
        return _rsm_mean_snapshot(payload, key, bounds, plane)
    names = tuple(n for n, _ in payload.axes)
    units = dict(payload.inspection.axis_units)
    values = payload.intensity
    axes = payload.axes
    kept = list(range(len(names)))
    if plane is not None:
        k = names.index(plane)
        if coordinate is not None:
            if index is not None:
                raise ValueError('FIT_SLICE_INDEX_INVALID: give a plane index or a coordinate, not both')
            index = _plane_index(axes[k][1], coordinate)
        if type(index) is not int or not 0 <= index < values.shape[k]:
            raise ValueError(f'FIT_SLICE_INDEX_INVALID: {plane} has bins 0 to {values.shape[k] - 1}')
        slices = [slice(None)] * 3
        slices[k] = index
        values = values[tuple(slices)]
        axes = tuple(item for i, item in enumerate(axes) if i != k)
        kept.remove(k)
    selectors, selected = [], []
    for name, coords in axes:
        low, high = dict(bounds)[name]
        found = np.flatnonzero((coords >= low) & (coords <= high))
        if found.size < 2:
            raise ValueError(f'FIT_REGION_EMPTY: {name} needs at least two bins')
        selector = slice(int(found[0]), int(found[-1]) + 1)
        selectors.append(selector)
        selected.append(FitAxis(name, units[name] or 'r.l.u.', coords[selector]))
    shape = tuple(axis.values.size for axis in selected)
    if np.prod(shape) > (100_000 if len(shape) == 3 else 1_000_000):
        raise ValueError('FIT_REGION_POINT_LIMIT: narrow the native ranges')
    matrix, reason = rsm_reciprocal_metric(payload)
    return FitInputSnapshot(key, tuple(selected), values[tuple(selectors)],
                            reciprocal_transform=None if matrix is None else matrix[:, kept],
                            reciprocal_reason=reason)


def _rsm_mean_snapshot(payload, key, bounds, plane):
    """``rsm_region_snapshot``'s mean map: the box cropped by coordinate (the normal's range may be one bin, as the RSM
    page sends an exact one-bin range), its output sized before reducing, then the viewer's own finite mean
    (``finite_mean_map``, with its work budget), the in-plane axes in native order."""
    from xrd_tools.session.rsm_viewer_model import RSMViewerRefused, finite_mean_map
    names = tuple(n for n, _ in payload.axes)
    units = dict(payload.inspection.axis_units)
    normal = names.index(plane)
    limits = dict(bounds)
    selectors, selected, kept = [], [], []
    for position, (name, coords) in enumerate(payload.axes):
        low, high = limits[name]
        found = np.flatnonzero((coords >= low) & (coords <= high))
        if position == normal and not found.size:
            raise ValueError(f'FIT_REGION_EMPTY: no {name} bin lies in the averaged {name} range')
        if position != normal and found.size < 2:
            raise ValueError(f'FIT_REGION_EMPTY: {name} needs at least two bins')
        selectors.append(slice(int(found[0]), int(found[-1]) + 1))
        if position != normal:
            selected.append(FitAxis(name, units[name] or 'r.l.u.', coords[selectors[-1]]))
            kept.append(position)
    if np.prod(tuple(axis.values.size for axis in selected)) > 1_000_000:
        raise ValueError('FIT_REGION_POINT_LIMIT: narrow the native ranges')
    try:
        values = finite_mean_map(payload.intensity[tuple(selectors)], normal)
    except RSMViewerRefused as refused:
        raise ValueError(f'FIT_REGION_POINT_LIMIT: the mean over this box needs more memory than the RSM viewer allows '
                         f'({refused}); narrow the native ranges') from refused
    matrix, reason = rsm_reciprocal_metric(payload)
    return FitInputSnapshot(key, tuple(selected), values,
                            reciprocal_transform=None if matrix is None else matrix[:, kept],
                            reciprocal_reason=reason)


def rsm_reciprocal_transform(payload):
    """Physical widths require a persisted metric; absence is explicit, never inferred."""
    from xrd_tools.rsm.coordinate_frame import RSMCoordinateFrame, rsm_coordinate_matrix
    frame = _rsm_frame(payload)
    if frame is RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU:
        return np.eye(3)
    provenance = json.loads(payload.provenance_json)
    recorded = provenance.get('geometry', {}).get('ub')
    matrices = ([recorded] if recorded is not None else
                [item.get('ub') for item in provenance.get('members', ()) if item.get('ub') is not None])
    if not matrices or any(not np.array_equal(matrices[0], matrix) for matrix in matrices[1:]):
        return None
    # RSM's persisted UB is in the Q convention consumed by rsm_coordinate_matrix.
    return rsm_coordinate_matrix(frame, matrices[0])


def rsm_reciprocal_metric(payload):
    """``(matrix, reason)``: the persisted metric (``rsm_reciprocal_transform``) and "", or None and why: an H/K/L
    result without one UB (``RECIPROCAL_TRANSFORM_REQUIRED``) or with a recorded UB the matrix owner refuses
    (``RECIPROCAL_TRANSFORM_INVALID``). Never raises for the UB, so a native fit runs without it (review 1 F6)."""
    try:
        matrix = rsm_reciprocal_transform(payload)
    except (ValueError, TypeError) as error:
        return None, f'RECIPROCAL_TRANSFORM_INVALID: the recorded UB is not a usable metric ({error})'
    if matrix is None:
        return None, ('RECIPROCAL_TRANSFORM_REQUIRED: this H/K/L result records no single UB, which widths in '
                      'inverse angstrom and correlation lengths need (reduce it with its UB)')
    return np.asarray(matrix, dtype=float), ''


# ---- one brightest-spot owner (NEXT-1212-RSM-FITTING; his "Brightest spot, 3-bin box") ---------------------------

#: voxels scored per block of leading-axis planes, so a large volume holds a few block-sized float64 arrays
_SPOT_BLOCK_VOXELS = 1 << 21
_SPOT_CACHE: "OrderedDict[tuple, tuple[int, ...]]" = OrderedDict()
_SPOT_CACHE_LOCK = threading.Lock()
_SPOT_CACHE_SIZE = 32


def _box_sum(array):
    """Each element's clipped 3 x 3 (x 3) neighbourhood sum, in place of a copy."""
    total = array.copy()
    for axis in range(array.ndim):
        if array.shape[axis] < 2:
            continue
        shifted = total.copy()
        lead = [slice(None)] * array.ndim
        rest = [slice(None)] * array.ndim
        lead[axis], rest[axis] = slice(1, None), slice(None, -1)
        total[tuple(lead)] += shifted[tuple(rest)]
        total[tuple(rest)] += shifted[tuple(lead)]
    return total


def _edge_counts(n):
    """How many of the 3 neighbours along an axis of length ``n`` lie inside it."""
    counts = np.full(n, 3.0)
    if n == 1:
        counts[:] = 1.0
    else:
        counts[0] = counts[-1] = 2.0
    return counts


def brightest_spot(data) -> tuple[int, ...]:
    """The brightest spot of a 2-D or 3-D array, as an index tuple (HANDOFF item 5).

    Score: the NaN-mean of each voxel's 3 x 3 (x 3) neighbourhood, clipped at the edges, over voxels that are finite
    themselves and have at least half of their (clipped) neighbourhood finite; the highest score wins, a tie the lowest
    flat index. With no such voxel, the brightest finite voxel; with none, ``FIT_INPUT_EMPTY``. Sums and counts are
    float64, a block of leading planes at a time."""
    data = np.asarray(data)
    if data.ndim not in (2, 3) or data.size == 0:
        raise ValueError('brightest_spot takes a non-empty 2-D or 3-D array')
    shape = data.shape
    plane = int(np.prod(shape[1:]))
    block = max(1, _SPOT_BLOCK_VOXELS // max(plane, 1))
    edges = [_edge_counts(n) for n in shape[1:]]
    size_rest = edges[0] if len(edges) == 1 else np.multiply.outer(edges[0], edges[1])
    lead_counts = _edge_counts(shape[0])
    best = (-np.inf, None)
    brightest = (-np.inf, None)
    for start in range(0, shape[0], block):
        stop = min(shape[0], start + block)
        low, high = max(0, start - 1), min(shape[0], stop + 1)
        slab = np.asarray(data[low:high], dtype=np.float64)
        finite = np.isfinite(slab)
        sums = _box_sum(np.where(finite, slab, 0.0))
        counts = _box_sum(finite.astype(np.float64))
        rows = slice(start - low, start - low + (stop - start))
        sums, counts, own = sums[rows], counts[rows], finite[rows]
        values = slab[rows]
        sizes = lead_counts[start:stop].reshape((-1,) + (1,) * (data.ndim - 1)) * size_rest
        eligible = own & (2.0 * counts >= sizes)
        if eligible.any():
            scores = np.where(eligible, sums / np.where(counts > 0, counts, 1.0), -np.inf)
            at = int(np.argmax(scores))
            if scores.flat[at] > best[0]:
                best = (float(scores.flat[at]), start * plane + at)
        if own.any():
            raw = np.where(own, values, -np.inf)
            at = int(np.argmax(raw))
            if raw.flat[at] > brightest[0]:
                brightest = (float(raw.flat[at]), start * plane + at)
    chosen = best[1] if best[1] is not None else brightest[1]
    if chosen is None:
        raise ValueError('FIT_INPUT_EMPTY: the result holds no finite intensity')
    return tuple(int(i) for i in np.unravel_index(chosen, shape))


def rsm_brightest_spot(payload) -> tuple[int, ...]:
    """``brightest_spot`` of an admitted RSM result's volume, cached per result (path and admission fingerprint).
    Blocking: hosts call it on their fit worker."""
    key = (str(payload.inspection.path), str(payload.result_fingerprint))
    with _SPOT_CACHE_LOCK:
        if key in _SPOT_CACHE:
            _SPOT_CACHE.move_to_end(key)
            return _SPOT_CACHE[key]
    spot = brightest_spot(payload.intensity)
    with _SPOT_CACHE_LOCK:
        _SPOT_CACHE[key] = spot
        while len(_SPOT_CACHE) > _SPOT_CACHE_SIZE:
            _SPOT_CACHE.popitem(last=False)
    return spot


# ---- the fit windows' file Source (NEXT-128-WINDOW-POLISH item 11) -------------------------------------------------
# The maintainer, 2026-11-03: "I think it will be good to have an option to choose a separate source than the nexus
# file selected in the main window in the fit windows ... This also fits well with the export jupyter idea"; his
# "Stored rows; fit the substrate (Recommended)". A source frame is its stored 1-D row, as written: Int's χ slice,
# monitor normalization and Set BG are display-only and never applied here (a substrate is the fit's template
# background). One reader serves the GUI's Reload, Fit and Batch and an exported notebook (``SourceReference``
# "int_1d"), so they read the same values.

#: frames read per ``read_1d_rows`` call in a batch; one chunk is held at a time
_INT_ROW_CHUNK = 64
#: the radial units Int's plot converts between (``scientific_axes._present_radial_axis``)
_DISPLAY_UNITS = frozenset({'q_A^-1', '2th_deg'})
_MAX_XYE_BYTES = 64 * 1024 * 1024
_UNREAD = object()


def _source_refused(code: str, detail: str) -> ValueError:
    return ValueError(f'FIT_SOURCE_{code}: {detail}')


def _row_digest(mode, unit, axis, values, sigma, *, wavelength=None) -> str:
    """One scientific fit input: mode, unit, arrays and wavelength (including unconverted q rows)."""
    import hashlib
    digest = hashlib.sha256()
    parts = (json.dumps({'mode': mode, 'unit': unit, 'wavelength_angstrom': wavelength},
                       sort_keys=True).encode('utf-8'),
             np.ascontiguousarray(axis, dtype='<f8').tobytes(), np.ascontiguousarray(values, dtype='<f8').tobytes(),
             b'' if sigma is None else np.ascontiguousarray(sigma, dtype='<f8').tobytes())
    for part in parts:
        digest.update(len(part).to_bytes(8, 'big'))
        digest.update(part)
    return digest.hexdigest()


class IntResultRows:
    """An Int NeXus result's stored 1-D rows in one ``mode`` as fit inputs (``FitInputSnapshot``), read in chunks of
    ``chunk`` frames with one chunk held, so a batch holds a bounded number of rows whatever the file's length.

    Each input is the frame's row on its stored axis, with its σ when stored, at the file's recorded wavelength (the
    monochromator's, as Int's Browse reads it; None when not recorded). ``unit`` places the rows on a displayed unit:
    q (Å⁻¹) and 2θ (°) convert with ``convert_radial_axis`` at that wavelength, as Int's plot converts them; any other
    difference is refused. A missing file, mode or frame is refused by name (``FIT_SOURCE_...``). Blocking: hosts call
    it on their fit worker."""

    def __init__(self, path, *, mode, entry='entry', unit=None, chunk=_INT_ROW_CHUNK):
        from pathlib import Path
        self.path = Path(path)
        self.mode, self.entry, self.unit = str(mode), str(entry), None if unit is None else str(unit)
        self._chunk = max(1, int(chunk))
        self._labels = None
        self._rows = None
        self._wavelength = _UNREAD
        self._file_facts = None

    def _check_file(self):
        """One loader binds one file generation, including cached rows and its separately read wavelength."""
        try:
            facts = self.path.stat()
        except OSError as error:
            raise _source_refused('UNREADABLE', f'the source file cannot be read: {self.path} ({error})') from None
        current = (facts.st_dev, facts.st_ino, facts.st_size, facts.st_mtime_ns, facts.st_ctime_ns)
        if self._file_facts is None:
            self._file_facts = current
        elif current != self._file_facts:
            raise _source_refused('CHANGED', f'{self.path.name} changed while its fit inputs were being read; '
                                            'choose or reload the source again')

    def _open(self):
        from xrd_tools.io.frame_view import FrameViewReader
        self._check_file()
        if not self.path.is_file():
            raise _source_refused('UNREADABLE', f'the source file is missing: {self.path}')
        return FrameViewReader(self.path, entry=self.entry, include_thumbnail=False, resolve_source=False)

    def _unreadable(self, error) -> ValueError:
        return _source_refused('UNREADABLE', f'{self.path.name} is not a readable xdart NeXus result: {error}')

    def _inventory(self, reader) -> tuple[int, ...]:
        if self._labels is None:
            modes = tuple(reader.modes_1d())
            if self.mode not in modes:
                raise _source_refused('MODE_MISSING', f'{self.path.name} has no 1-D mode {self.mode!r}; its modes are '
                                                      f'{", ".join(modes) or "none"}')
            self._labels = reader.labels_1d(self.mode)
        return self._labels

    def labels(self) -> tuple[int, ...]:
        """The frames with a stored row in the mode, ascending."""
        self._check_file()
        if self._labels is None:
            try:
                with self._open() as reader:
                    self._inventory(reader)
                    self._check_file()
            except ValueError as error:
                if str(error).startswith('FIT_SOURCE_'):
                    raise
                raise self._unreadable(error) from None
            except (OSError, RuntimeError, KeyError, TypeError) as error:
                raise self._unreadable(error) from None
        return self._labels

    def wavelength_angstrom(self) -> float | None:
        """The file's recorded wavelength in Å (None: not recorded), read once."""
        self._check_file()
        if self._wavelength is _UNREAD:
            from xrd_tools.core.energy import WavelengthUnit, canonical_wavelength_m
            from xrd_tools.io.browse_presentation import read_browse_presentation
            try:
                presentation, _mask = read_browse_presentation(self.path, entry=self.entry)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
                raise self._unreadable(error) from None
            # the persisted, unit-declared wavelength as Int's Browse takes it (``_browse_wavelength``): canonical
            # metres, a declared 1.0 Å kept as evidence; Int's plot converts it to Å as here
            value = canonical_wavelength_m(presentation.get('wavelength_m'), WavelengthUnit.METRE)
            self._wavelength = None if value is None else value * 1.0e10
            self._check_file()
        return self._wavelength

    def _rows_with(self, frame: int):
        self._check_file()
        if self._rows is not None and frame in self._rows.labels:
            return self._rows
        from bisect import bisect_left
        self._rows = None  # the held chunk goes before the next is read
        while True:
            try:
                with self._open() as reader:
                    labels = self._inventory(reader)
                    index = bisect_left(labels, frame)
                    if index == len(labels) or labels[index] != frame:
                        raise _source_refused('FRAME_MISSING', f'{self.path.name} has no frame {frame} in 1-D mode '
                                                               f'{self.mode!r}')
                    rows = reader.read_1d_rows(tuple(labels[index:index + self._chunk]), modes=(self.mode,))
                    self._check_file()
                break
            except ValueError as error:
                # Only the reader's explicit byte preflight refusal shrinks a chunk. Its scientific and
                # single-row limits stay strict, and the rejected bundle/reader closes before another read.
                if str(error) in {'Frame 1-D result byte projection exceeds limit',
                                  'retained physical-root bytes exceed limit'} and self._chunk > 1:
                    self._chunk = max(1, self._chunk // 2)
                    continue
                if str(error).startswith('FIT_SOURCE_'):
                    raise
                raise self._unreadable(error) from None
            except (OSError, RuntimeError, KeyError, TypeError) as error:
                raise self._unreadable(error) from None
        self._rows = next(mode for mode in rows.modes if mode.mode == self.mode)
        return self._rows

    def snapshot(self, frame) -> FitInputSnapshot:
        """Frame ``frame``'s stored row as a fit input (the class docstring)."""
        from xrd_tools.core import axis_from_unit
        if type(frame) is not int or frame < 0:
            raise _source_refused('INVALID', f'a source frame is a whole number, not {frame!r}')
        rows = self._rows_with(frame)
        values, sigma = rows.row(frame)
        axis = rows.axis
        x, label, unit = axis.values, axis.label, axis.unit
        wavelength = self.wavelength_angstrom()
        if self.unit is not None and self.unit != unit:
            if not {unit, self.unit} <= _DISPLAY_UNITS:
                raise _source_refused('AXIS_MISMATCH', f'{self.path.name} stores mode {self.mode!r} in {unit}, which '
                                                       f'does not convert to the displayed {self.unit}')
            if wavelength is None:
                raise _source_refused('WAVELENGTH_REQUIRED', f'{self.path.name} records no wavelength, which '
                                                             f'converting {unit} to {self.unit} needs')
            x = convert_radial_axis(np.asarray(x, dtype=float), unit, self.unit, wavelength)
            label, unit = axis_from_unit(self.unit, x).label, self.unit
        selection = (('meaning', 'radial'), ('frame', frame), ('mode', self.mode), ('entry', self.entry))
        if self.unit is not None:
            selection += (('unit', self.unit),)
        key = FitInputKey(f'{self.path.stem} frame {frame}', str(self.path),
                          _row_digest(self.mode, unit, x, values, sigma, wavelength=wavelength), 0, selection)
        snapshot = FitInputSnapshot(key, (FitAxis(label, unit, x),), values,
                                    wavelength_angstrom=wavelength, sigma=sigma)
        self._check_file()
        return snapshot


def int_frame_snapshot(path, frame, *, mode, entry='entry', unit=None) -> FitInputSnapshot:
    """One Int result frame's stored 1-D row as a fit input (``IntResultRows``, one frame read)."""
    return IntResultRows(path, mode=mode, entry=entry, unit=unit, chunk=1).snapshot(frame)


def xye_fit_snapshot(path, *, unit) -> FitInputSnapshot:
    """An .xye file's columns as a fit input on its chosen x ``unit`` (a file records none; its name only hints at it),
    with its σ column when present and no wavelength (``phase_fit_snapshot`` refuses it by name)."""
    import os
    from pathlib import Path
    from xrd_tools.core import axis_from_unit
    from xrd_tools.io.export import read_xye
    path = Path(path)
    try:
        size = os.stat(path).st_size
    except OSError as error:
        raise _source_refused('UNREADABLE', f'the source file cannot be read: {path} ({error.strerror or error})') \
            from None
    if size > _MAX_XYE_BYTES:
        raise _source_refused('UNREADABLE', f'{path.name} is over 64 MiB')
    try:
        x, y, sigma = read_xye(path, strict=True)
    except Exception as error:  # noqa: BLE001 - a source file is user input
        raise _source_refused('UNREADABLE', f'{path.name} is not a two- or three-column .xye table: {error}') from None
    x = np.asarray(x, dtype=float)
    key = FitInputKey(path.stem, str(path), _row_digest('xye', str(unit), x, y, sigma), 0,
                      (('meaning', 'radial'), ('unit', str(unit))))
    return FitInputSnapshot(key, (FitAxis(axis_from_unit(str(unit), x).label, str(unit), x),), y, sigma=sigma)
