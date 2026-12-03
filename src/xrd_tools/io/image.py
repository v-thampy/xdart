# xrd_tools/io/image.py
"""
Detector-agnostic image I/O for xrd_tools.

Handles: EDF, TIFF, CBF, MarCCD, raw binary, Eiger HDF5, NeXus (.nxs).
HDF5 uses fabio with bounded h5py fallbacks for exact persisted selectors.
Eiger link stacks retain their master selectors on one open handle.
Masks come from pyFAI's detector registry, not hardcoded arrays.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fabio
import h5py
import numpy as np
from joblib import Parallel, delayed

from xrd_tools.io.output_path import NEW_OUTPUT_SUFFIX

logger = logging.getLogger(__name__)

SUPPORTED_EXTS = {".edf", ".tif", ".tiff", ".cbf", ".img", ".mar3450",
                  ".h5", ".hdf5", ".nxs", ".raw"}

# HDF5/NeXus-family suffixes for EXPLICIT reads.  ``.nexus`` belongs here (an
# explicitly opened processed output must read) but deliberately NOT in
# SUPPORTED_EXTS, which drives RAW discovery (find_image_files,
# sources.discover, sources.registry._image_is_candidate) — .nexus is
# output-only and must never be discovered as a raw input (P4/OUT-1).
_HDF5_READ_EXTS = {".h5", ".hdf5", ".nxs", ".cxi", NEW_OUTPUT_SUFFIX}


@dataclass(frozen=True, slots=True)
class DetectorImageLayout:
    """Pixel-free layout facts for one detector image container."""

    shape: tuple[int, int]
    dtype: str
    frame_count: int
    #: The detector saturation the file's header records (decision 39), or None.
    saturation: int | None = None


_COUNT_CUTOFF = re.compile(r"Count_cutoff\s+(\d+)\s*counts", re.IGNORECASE)


def pilatus_count_cutoff(header: object) -> int | None:
    """The ``Count_cutoff <n> counts`` a PILATUS header records, else None.

    ``header`` is the header text (a TIFF ImageDescription, a CBF
    ``_array_data.header_contents``) or a mapping of header values, which are
    searched in order. Two different cutoffs in one header are ambiguous: None.
    """
    from xrd_tools.core.invalid import saturation_count

    texts = header.values() if isinstance(header, dict) else (header,)
    found = set()
    for text in texts:
        if isinstance(text, bytes):
            text = text.decode("latin-1", errors="replace")
        if isinstance(text, str):
            found.update(saturation_count(int(match)) for match in _COUNT_CUTOFF.findall(text[:65536]))
    found.discard(None)
    return found.pop() if len(found) == 1 else None

# Established detector layouts for headerless binary frames.  This table is a
# headless I/O capability shared by the GUI and every FrameSource; matching is
# by exact payload byte count, never by filename or a best-effort reshape.
COMMON_RAW_DETECTOR_SHAPES: tuple[tuple[str, tuple[int, int]], ...] = (
    ("Pilatus 100k", (195, 487)),
    ("Pilatus 300k", (619, 487)),
    ("Pilatus 300kw", (195, 1475)),
    ("Pilatus 1M", (1043, 981)),
    ("Rayonix MX225", (3072, 3072)),
    ("Rayonix SX165", (2048, 2048)),
)


# Eiger content (CAL-HELD-BATCH-20261009).  Two independent facts of an open
# NeXus entry decide Eiger handling; the file name and extension never do.

def eiger_vendor_master(entry: Any) -> bool:
    """Whether an open NeXus *entry* is a DECTRIS Eiger master: its detector holds the
    vendor configuration (``detectorSpecific/eiger_fw_version``).  This alone makes the
    EIGER_MASTER kind (direct decode, the Average and discovery lanes)."""
    try:
        return (isinstance(entry, h5py.Group)
                and "instrument/detector/detectorSpecific/eiger_fw_version" in entry)
    except Exception:
        return False


def eiger_split_layout(entry: Any) -> bool:
    """Whether an open entry has linked detector segments, excluding counters."""
    from xrd_tools.io.nexus import _external_detector_segment_names

    try:
        data = entry.get("data") if isinstance(entry, h5py.Group) else None
        return isinstance(data, h5py.Group) and bool(_external_detector_segment_names(data))
    except Exception:
        return False


def eiger_content(path: Path | str) -> tuple[bool, bool]:
    """Content facts at *path*. Re-read link headers: targets can land without
    changing the master's stat. A file that cannot be read is neither."""
    from xrd_tools.io.bluesky_nexus import resolve_nxentry

    try:
        with h5py.File(path, "r") as handle:
            entry = resolve_nxentry(handle, "entry")
            return eiger_vendor_master(entry), eiger_split_layout(entry)
    except Exception:
        return False, False


def resolve_detector_shape(
    detector: str | tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """
    Resolve a detector identifier to a ``(rows, cols)`` pixel shape.

    Parameters
    ----------
    detector : str, (rows, cols), or None
        * **str** — pyFAI detector name (e.g. ``'pilatus100k'``,
          ``'pilatus300k'``).  Looked up via
          ``pyFAI.detectors.detector_factory``.
        * **tuple** — passed through unchanged.
        * **None** — returns *None*.

    Returns
    -------
    (int, int) or None
    """
    if detector is None:
        return None
    if isinstance(detector, (tuple, list)):
        return tuple(detector)  # type: ignore[return-value]
    try:
        import pyFAI.detectors as detectors
        det = detectors.detector_factory(detector)
        return det.shape  # type: ignore[return-value]
    except Exception:
        logger.warning("Could not resolve detector shape for: %s", detector)
        return None


def infer_raw_detector_shape(
    path: Path | str,
    *,
    raw_dtype: str = "int32",
    raw_header_skip: int = 0,
) -> tuple[int, int] | None:
    """Infer a known headerless RAW shape from its exact payload byte count.

    A shape is returned only when one unique established detector layout
    matches.  Unknown or ambiguous payloads return ``None`` so callers can ask
    for explicit dimensions rather than silently interpreting the pixels with
    the wrong geometry.
    """
    path = Path(path)
    header_skip = int(raw_header_skip)
    if header_skip < 0:
        raise ValueError("raw_header_skip must be non-negative")
    payload_bytes = path.stat().st_size - header_skip
    shape = raw_detector_shape_for_payload(payload_bytes, raw_dtype=raw_dtype)
    if shape is not None:
        logger.debug(
            "Inferred headerless RAW shape %sx%s for %s from %d payload bytes",
            shape[0], shape[1], path, payload_bytes,
        )
    return shape


def raw_detector_shape_for_payload(
    payload_bytes: int, *, raw_dtype: str = "int32",
) -> tuple[int, int] | None:
    """The one established layout whose frame is exactly ``payload_bytes`` long, else ``None``."""
    itemsize = np.dtype(raw_dtype).itemsize
    if payload_bytes < 0 or payload_bytes % itemsize:
        return None
    pixel_count = payload_bytes // itemsize
    matches = {
        shape for _name, shape in COMMON_RAW_DETECTOR_SHAPES
        if int(shape[0]) * int(shape[1]) == pixel_count
    }
    return matches.pop() if len(matches) == 1 else None


def read_detector_image_layout(
    path: Path | str,
    *,
    detector_shape: tuple[int, int] | None = None,
    detector: str | tuple[int, int] | None = None,
    raw_dtype: str = "int32",
    raw_header_skip: int = 0,
) -> DetectorImageLayout:
    """Read only detector header/layout facts, never a pixel allocation."""
    from xrd_tools.io.nexus import _read_saturation

    selected = Path(path)
    suffix = selected.suffix.lower()
    saturation = None
    if suffix in _HDF5_READ_EXTS:
        if eiger_content(selected)[1]:
            from xrd_tools.io.nexus import open_nexus_image_stack
            with open_nexus_image_stack(selected) as stack:
                shape = tuple(int(value) for value in stack.shape[1:])
                dtype = np.dtype(stack.dtype)
                frame_count = int(stack.shape[0])
            with h5py.File(selected, "r") as handle:
                saturation = _read_saturation(handle.get("entry"))
        else:
            with h5py.File(selected, "r") as handle:
                dataset = _find_hdf5_image_dataset(handle)
                shape = tuple(int(value) for value in dataset.shape[-2:])
                dtype = np.dtype(dataset.dtype)
                frame_count = int(dataset.shape[0]) if dataset.ndim == 3 else 1
                # the saturation the entry holding this image records: /entry, /entry1, ... (an image
                # at the root: /entry's, as before; Codex terminal review F2)
                parts = dataset.name.strip("/").split("/")
                saturation = _read_saturation(handle.get(parts[0] if len(parts) > 1 else "entry"))
    elif suffix in {".tif", ".tiff"}:
        import tifffile

        with tifffile.TiffFile(selected) as handle:
            pages = handle.pages
            if not pages:
                raise ValueError("detector layout has no frames")
            first = pages[0]
            shape = tuple(int(value) for value in first.shape)
            dtype = np.dtype(first.dtype)
            frame_count = len(pages)
            saturation = pilatus_count_cutoff(first.description)
    elif suffix == ".raw":
        dtype = np.dtype(raw_dtype)
        shape_value = detector_shape or resolve_detector_shape(detector)
        if shape_value is None:
            shape_value = infer_raw_detector_shape(
                selected, raw_dtype=dtype.str, raw_header_skip=raw_header_skip,
            )
        if shape_value is None:
            raise ValueError("raw detector layout requires an exact shape")
        shape = tuple(int(value) for value in shape_value)
        header = int(raw_header_skip)
        expected = header + int(shape[0]) * int(shape[1]) * int(dtype.itemsize)
        if header < 0 or selected.stat().st_size != expected:
            raise ValueError("raw detector layout does not match the exact file size")
        frame_count = 1
    else:
        image = fabio.openheader(selected)
        try:
            shape = tuple(int(value) for value in image.shape)
            dtype = np.dtype(image.dtype)
            frame_count = int(getattr(image, "nframes", 1))
            saturation = pilatus_count_cutoff(dict(getattr(image, "header", None) or {}))
        finally:
            image.close()
    if len(shape) != 2 or any(value <= 0 for value in shape):
        raise ValueError("detector image layout must be exactly two-dimensional")
    if frame_count <= 0:
        raise ValueError("detector image layout has an invalid frame count")
    return DetectorImageLayout((shape[0], shape[1]), dtype.str, frame_count, saturation)


def get_detector_mask(detector_name: str) -> np.ndarray | None:
    """
    Get bad-pixel mask from pyFAI detector registry.

    Parameters
    ----------
    detector_name : str
        pyFAI detector name e.g. 'Pilatus300k', 'Eiger1M'.

    Returns
    -------
    np.ndarray or None
        Boolean mask, or None if detector not found.
    """
    try:
        import pyFAI.detectors as detectors
        det = detectors.detector_factory(detector_name)
        mask = det.get_mask()
        return np.asarray(mask) if mask is not None else None
    except Exception:
        logger.warning("Could not get mask for detector: %s", detector_name)
        return None


def load_mask(
    mask: np.ndarray | Path | str,
    threshold: float | None = None,
    data: np.ndarray | None = None,
) -> np.ndarray:
    """
    Load or build a boolean bad-pixel mask from various inputs.

    Parameters
    ----------
    mask : ndarray, path-like
        * **ndarray** — used directly.  Boolean arrays are returned as-is.
          Integer/float arrays are converted: non-zero values → ``True`` (bad).
        * **str / Path** — path to an ``.edf`` or ``.npy`` mask file.
          The file is read via :func:`read_image` and non-zero pixels are
          treated as bad.
    threshold : float, optional
        If given **and** *data* is provided, pixels in *data* exceeding
        this value are OR-ed into the mask.
    data : ndarray, optional
        Image data used for the *threshold* mask.  Ignored if *threshold*
        is None.

    Returns
    -------
    np.ndarray
        Boolean mask, ``True`` = bad pixel.
    """
    if isinstance(mask, (str, Path)):
        if Path(mask).suffix.lower() not in {".edf", ".npy"}:
            raise ValueError("Mask files must use .edf or .npy")
        # Preserve the source dtype while decoding.  The boolean comparison
        # already treats NaN as bad, and avoiding the historical float64
        # promotion keeps the admission bound representative of peak storage.
        arr = read_image(
            Path(mask), preserve_dtype=True, exact_frame=True,
        )
        bool_mask = np.asarray(arr) != 0
    elif isinstance(mask, np.ndarray):
        if mask.dtype == bool:
            bool_mask = mask.copy()
        else:
            bool_mask = np.asarray(mask) != 0
    else:
        raise TypeError(
            f"mask must be an ndarray or a file path, got {type(mask).__name__}"
        )

    if threshold is not None and data is not None:
        bool_mask = bool_mask | (data > threshold) | np.isnan(data)

    return bool_mask


def read_image(
    path: Path | str,
    frame: int = 0,
    rotation: int = 0,
    mask: np.ndarray | None = None,
    threshold: float | None = None,
    detector_shape: tuple[int, int] | None = None,
    detector: str | tuple[int, int] | None = None,
    raw_dtype: str = "int32",
    raw_header_skip: int = 0,
    dataset_path: str | None = None,
    preserve_dtype: bool = False,
    exact_frame: bool = False,
    *,
    flip_horizontal: bool = False,
) -> np.ndarray:
    """
    Read a single detector image frame.

    Parameters
    ----------
    path : path-like
        Image file. Supported: EDF, TIFF, CBF, raw binary, HDF5 (NeXus/Eiger),
        NPY (saved NumPy array, e.g. a mask).
    frame : int
        Frame index for multi-frame files. Ignored for single-frame files.
    rotation : int
        Clockwise rotation in degrees, must be a multiple of 90.
    mask : ndarray of bool, optional
        Pixels set True are replaced with NaN.
    threshold : float, optional
        Pixels above this value are replaced with NaN.
    detector_shape : (rows, cols), optional
        Detector dimensions for raw binary files.  If omitted, an exact unique
        match among established detector layouts is inferred from the payload
        byte count.  Unknown layouts require explicit dimensions.  The shape
        is also used as the reshape target for the fallback binary reader.
    detector : str or (rows, cols), optional
        Alternative to *detector_shape*.  If a string (e.g.
        ``'pilatus100k'``, ``'pilatus300k'``), the shape is resolved via
        ``pyFAI.detectors.detector_factory``.  A tuple is treated the
        same as *detector_shape*.  If both *detector* and
        *detector_shape* are given, *detector_shape* takes precedence.
    raw_dtype : str
        NumPy dtype string for raw binary files (default ``'int32'``).
    raw_header_skip : int
        Bytes to skip at the start of raw binary files (default ``0``).
    flip_horizontal : bool
        Mirror the horizontal detector axis after rotation.
    Returns
    -------
    np.ndarray
        Float64 image array, NaN where masked or above threshold.
    """
    path = Path(path)
    ext = path.suffix.lower()
    if type(flip_horizontal) is not bool:
        raise TypeError("horizontal source flip must be boolean")
    if (type(preserve_dtype) is not bool or type(exact_frame) is not bool or
            (dataset_path is not None and (type(dataset_path) is not str or not dataset_path))):
        raise TypeError("dataset selector/native-dtype policy is malformed")
    if exact_frame and (type(frame) is not int or frame < 0):
        raise TypeError("exact frame index must be a nonnegative integer")

    # Resolve detector shape: explicit tuple wins, then detector name lookup
    shape = detector_shape or resolve_detector_shape(detector)
    if ext == ".raw" and shape is None:
        shape = infer_raw_detector_shape(
            path, raw_dtype=raw_dtype, raw_header_skip=raw_header_skip)

    if ext == ".npy":
        # Saved NumPy array (e.g. a boolean/integer mask).  fabio can't open
        # these, so load directly; index a stacked array by frame.
        arr = np.load(path)
        if arr.ndim > 2:
            arr = arr[frame]
        elif exact_frame and frame:
            raise IndexError("single-frame source has only frame 0")
    elif dataset_path is not None and ext in {
        ".h5", ".hdf5", ".nxs", NEW_OUTPUT_SUFFIX,
    }:
        if not exact_frame:
            _reject_if_processed_xdart(path)
        arr = _read_hdf5_frame(path, frame, dataset_path, exact=exact_frame)
    elif ext in _HDF5_READ_EXTS and eiger_content(path)[1]:
        from xrd_tools.io.nexus import open_nexus_image_stack
        with open_nexus_image_stack(path) as stack:
            arr = np.asarray(stack[frame])
    elif ext in _HDF5_READ_EXTS:
        # Keep HDF traversal on the guarded h5py route.  A fabio fallback can
        # dereference an ExternalLink behind the checked master without exposing
        # the target owner for processed-output authentication.
        arr = _read_hdf5_frame(path, frame, exact=exact_frame)
    else:
        # EDF, TIFF, CBF, raw, etc. — try fabio, fall back to raw binary
        try:
            arr = _read_fabio_frame(path, frame, exact=exact_frame)
        except Exception:
            if shape is None:
                raise
            if exact_frame and frame:
                raise IndexError("single-frame source has only frame 0")
            logger.debug("fabio could not open %s, falling back to raw binary",
                         path)
            arr = _read_raw_binary(path, shape, raw_dtype, raw_header_skip)

    if not preserve_dtype or threshold is not None or mask is not None:
        arr = arr.astype(float, copy=False)

    if threshold is not None:
        arr[arr > threshold] = np.nan
    if mask is not None:
        arr[np.asarray(mask, dtype=bool)] = np.nan

    oriented = apply_rotation(arr, rotation)
    return np.ascontiguousarray(np.flip(oriented, axis=-1)) if flip_horizontal else oriented


def read_image_stack(
    path: Path | str,
    mask: np.ndarray | None = None,
    threshold: float | None = None,
    rotation: int = 0,
    reduce: str | None = None,       # None | 'mean' | 'sum'
) -> np.ndarray:
    """
    Load all frames from a multi-frame file as a 3D stack.

    Parameters
    ----------
    reduce : {None, 'mean', 'sum'}
        If given, collapse the frame axis before returning.
    """
    path = Path(path)
    ext = path.suffix.lower()

    if reduce in {"mean", "sum"}:
        if ext in _HDF5_READ_EXTS:
            _reject_if_processed_xdart(path)
        return _reduce_image_stack(
            path,
            mask=mask,
            threshold=threshold,
            rotation=rotation,
            reduce=reduce,
        )

    if ext in _HDF5_READ_EXTS:
        if eiger_content(path)[1]:
            from xrd_tools.io.nexus import open_nexus_image_stack
            with open_nexus_image_stack(path) as stack:
                arr = np.asarray(stack[:])
        else:
            arr = _read_hdf5_stack(path)
    else:
        # Eiger master files + all non-HDF5 formats go through fabio
        arr = _read_fabio_stack(path)

    arr = arr.astype(float, copy=False)
    if threshold is not None:
        arr[arr > threshold] = np.nan
    if mask is not None:
        arr[:, np.asarray(mask, dtype=bool)] = np.nan

    arr = apply_rotation(arr, rotation)

    return arr


def _reduce_image_stack(
    path: Path,
    *,
    mask: np.ndarray | None,
    threshold: float | None,
    rotation: int,
    reduce: str,
) -> np.ndarray:
    """Fold a multi-frame image file without materializing the full stack."""
    n_frames = count_frames(path)
    if n_frames <= 0:
        raise ValueError(f"Could not determine frame count for {path}")

    total: np.ndarray | None = None
    counts: np.ndarray | None = None
    for frame_idx in range(n_frames):
        frame = read_image(
            path,
            frame=frame_idx,
            mask=mask,
            threshold=threshold,
            rotation=rotation,
        )
        if total is None:
            total = np.zeros_like(frame, dtype=float)
            if reduce == "mean":
                counts = np.zeros(frame.shape, dtype=np.int64)
        valid = ~np.isnan(frame)
        total[valid] += frame[valid]
        if counts is not None:
            counts[valid] += 1

    if total is None:
        return np.empty((0, 0), dtype=float)
    if reduce == "sum":
        return total

    assert counts is not None
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / counts
    mean[counts == 0] = np.nan
    return mean


def read_images_parallel(
    paths: Sequence[Path | str],
    rotation: int = 0,
    mask: np.ndarray | None = None,
    threshold: float | None = None,
    n_jobs: int = -1,
    detector_shape: tuple[int, int] | None = None,
    detector: str | tuple[int, int] | None = None,
    raw_dtype: str = "int32",
    raw_header_skip: int = 0,
) -> np.ndarray:
    """
    Read a list of single-frame image files in parallel.
    Returns a 3D array of shape (n_files, ny, nx).

    Parameters
    ----------
    detector : str or (rows, cols), optional
        See :func:`read_image`.
    """
    if not paths:
        return np.empty((0, 0, 0))

    frames = Parallel(n_jobs=n_jobs, require="sharedmem")(
        delayed(read_image)(
            p, mask=mask, threshold=threshold, rotation=rotation,
            detector_shape=detector_shape, detector=detector,
            raw_dtype=raw_dtype, raw_header_skip=raw_header_skip,
        )
        for p in paths
    )
    return np.stack([f for f in frames if f is not None])


_SHARED_LISTINGS = contextvars.ContextVar("xdart_shared_image_listings", default=None)


@contextlib.contextmanager
def shared_image_listings(*, all_stems=False, folder_entries=None):
    """Within this block, :func:`find_image_files` lists each (folder, stem, extensions) once and reuses it
    (NEXT-1210-RESPONSIVENESS C-16: a search of a SPEC file's scans listed a 20,700-image folder twice per scan, about
    0.94 s each). One search's own scope: images that arrive during it are found by the next search. Nested blocks
    share the outermost one's listings.

    ``folder_entries`` (RSM-APPEND-FAST-SKIP-1228): True for a scope that lists each folder once with ``os.scandir``
    and keeps its entries (:func:`shared_folder_entries`: names, kinds, sizes and times, which on Windows come with
    the listing), or a mapping of folder to such entries to start from (a Run's one listing, reused). Image matching
    and SPEC admission then read the entries instead of globbing and testing each file."""
    if _SHARED_LISTINGS.get() is None:
        shared = {"all_stems": all_stems, "entries": folder_entries is not None and folder_entries is not False}
        if isinstance(folder_entries, dict):
            for folder, entries in folder_entries.items():
                shared["folder-entries", os.path.normcase(os.fspath(Path(folder)))] = entries
        token = _SHARED_LISTINGS.set(shared)
    else:
        token = None
    try:
        yield
    finally:
        if token is not None:
            _SHARED_LISTINGS.reset(token)


def shared_folder_entries(directory):
    """Inside a scope with folder entries (``shared_image_listings(folder_entries=...)``): the folder's one
    ``os.scandir`` as {name: ``os.DirEntry``}, an unreadable folder listing nothing as a glob does; None otherwise."""
    shared = _SHARED_LISTINGS.get()
    if shared is None or not shared.get("entries"):
        return None
    key = ("folder-entries", os.path.normcase(os.fspath(Path(directory))))  # one listing per folder, any spelling
    if key not in shared:
        try:
            with os.scandir(directory) as listing:
                shared[key] = {entry.name: entry for entry in listing}
        except OSError:
            shared[key] = {}
    return shared[key]


def shared_listing(key, build):
    """Inside :func:`shared_image_listings`, ``build()`` once per ``key`` for the search (C-16: an index of a
    listing, made once); outside it, ``build()``."""
    shared = _SHARED_LISTINGS.get()
    if shared is None:
        return build()
    if key not in shared:
        shared[key] = build()
    return shared[key]


def share_image_inventory(files):
    """Expose the files of a directory discovery sweep to scoped image matching."""
    shared = _SHARED_LISTINGS.get()
    if shared is not None and shared.get("all_stems"):
        folders = {}
        for path in files:
            folders.setdefault(path.parent, []).append(path)
        for folder, paths in folders.items():
            shared["image-folder", folder] = tuple(paths)


def find_image_files(
    directory: Path | str,
    stem: str | None = None,
    exts: set[str] | None = None,
) -> list[Path]:
    """
    Find image files in a directory, optionally filtered by stem pattern and extension.
    Returns naturally sorted list (so scan_10 comes after scan_9). Inside :func:`shared_image_listings` a listing is
    made once and reused.
    """
    from natsort import os_sorted   # optional dep, graceful fallback below
    directory = Path(directory)
    exts = exts or SUPPORTED_EXTS
    shared = _SHARED_LISTINGS.get()
    key = (os.fspath(directory), stem or "", frozenset(exts))
    if shared is not None and key in shared:
        return list(shared[key])
    pattern = f"*{stem}*" if stem else "*"
    entries = shared_folder_entries(directory) if shared is not None else None
    if entries is not None:  # the scope's one scandir, matched as a glob of the folder matches (fnmatch's case rule)
        from fnmatch import fnmatch
        candidates = [directory / name for name in entries
                      if Path(name).suffix.lower() in exts and fnmatch(name, pattern)]
    elif shared is not None and shared.get("all_stems"):
        from fnmatch import fnmatch
        children = shared_listing(("image-folder", directory), lambda: tuple(directory.glob("*")))
        candidates = [p for p in children if p.suffix.lower() in exts and fnmatch(p.name, pattern)]
    else:
        candidates = [p for p in directory.glob(pattern) if p.suffix.lower() in exts]
    try:
        found = os_sorted(candidates)
    except Exception:
        found = sorted(candidates)
    if shared is not None:
        shared[key] = tuple(found)
    return found


def read_nexus_frame(
    path: Path | str,
    frame: int = 0,
    dataset_path: str | None = None,
) -> np.ndarray:
    """
    Read a single image frame from a NeXus / HDF5 file.

    This is a convenience wrapper that opens the file, locates the
    image dataset (either via *dataset_path* or automatic discovery),
    and returns a single frame as a 2-D float array.

    Parameters
    ----------
    path : path-like
        NeXus (``.nxs``) or HDF5 file.
    frame : int
        0-based frame index.  Ignored when the dataset is 2-D.
    dataset_path : str, optional
        Explicit internal HDF5 path to the image dataset
        (e.g. ``'/entry/data/data'``).  If *None*, the dataset is
        found automatically via :func:`_find_hdf5_image_dataset`.

    Returns
    -------
    np.ndarray
        Float64 2-D image array.
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        from xrd_tools.io.processed_scan_id import require_raw_input
        require_raw_input(f)
        if dataset_path is not None:
            ds = f[dataset_path]
        else:
            ds = _find_hdf5_image_dataset(f)
        require_raw_input(ds)
        if ds.ndim == 2:
            return np.asarray(ds[:], dtype=float)
        return np.asarray(ds[frame], dtype=float)


def nexus_info(path: Path | str) -> dict:
    """
    Return metadata about the image dataset in a NeXus / HDF5 file.

    Parameters
    ----------
    path : path-like
        NeXus or HDF5 file.

    Returns
    -------
    dict
        Keys: ``dataset_path`` (str), ``shape`` (tuple), ``dtype``,
        ``nframes`` (int).
    """
    path = Path(path)
    with h5py.File(path, "r") as f:
        ds = _find_hdf5_image_dataset(f)
        nframes = ds.shape[0] if ds.ndim >= 3 else 1
        return {
            "dataset_path": ds.name,
            "shape": ds.shape,
            "dtype": str(ds.dtype),
            "nframes": nframes,
        }


def apply_rotation(arr: np.ndarray, rotation: int) -> np.ndarray:
    """Rotate array by `rotation` degrees (multiple of 90), 2D or 3D."""
    if rotation % 90 != 0:
        raise ValueError(f"rotation must be a multiple of 90, got {rotation}")
    k = (rotation // 90) % 4
    if k == 0:
        return arr
    axes = (1, 2) if arr.ndim == 3 else None
    return np.rot90(arr, k, axes=axes) if axes else np.rot90(arr, k)


def count_frames(path: Path | str) -> int:
    """
    Return the number of frames in an image file.

    Parameters
    ----------
    path : path-like
        Image file (any format supported by fabio, or HDF5).

    Returns
    -------
    int
        Number of frames, or 0 if the file cannot be read.
    """
    path = Path(path)
    ext = path.suffix.lower()
    try:
        if ext in _HDF5_READ_EXTS and eiger_content(path)[1]:
            from xrd_tools.io.nexus import open_nexus_image_stack
            with open_nexus_image_stack(path) as stack:
                return int(stack.shape[0])
        if ext in _HDF5_READ_EXTS:
            with h5py.File(path, "r") as f:
                ds = _find_hdf5_image_dataset(f)
                return ds.shape[0] if ds.ndim >= 3 else 1
        else:
            with fabio.open(path) as f:
                return f.nframes
    except ValueError as exc:
        from xrd_tools.io.processed_scan_id import ProcessedXdartInputError
        if isinstance(exc, ProcessedXdartInputError):
            raise
        # A valid HDF5/NeXus acquisition may intentionally contain no detector
        # frames (alignment/diode-only scans are common in mixed beamline
        # directories).  That is a normal zero-frame classification, not a
        # damaged file.  Keep genuinely unreadable/torn containers on the
        # warning path below.
        if (ext in _HDF5_READ_EXTS
                and str(exc).startswith("No 2-D+ dataset found")):
            logger.debug("No detector image dataset in %s", path)
            return 0
        logger.warning("Could not determine frame count for %s", path)
        logger.debug("count_frames failed for %s", path, exc_info=True)
        return 0
    except Exception:
        # exc_info at DEBUG so a beamtime recurrence is diagnosable from
        # the log (the WARNING alone cannot distinguish locking vs broken
        # links vs a processed-output file swept into the source tree).
        logger.warning("Could not determine frame count for %s", path)
        logger.debug("count_frames failed for %s", path, exc_info=True)
        return 0


# --- private helpers ---

def _read_fabio_frame(path: Path, frame: int, *, exact: bool = False) -> np.ndarray:
    """Read a single frame via fabio (works for all formats incl. Eiger)."""
    with fabio.open(path) as f:
        if exact and not 0 <= frame < f.nframes:
            raise IndexError(f"frame index {frame} out of range [0, {f.nframes})")
        if f.nframes == 1 or frame == 0:
            return np.asarray(f.data)
        return np.asarray(f.get_frame(frame).data)


def _read_fabio_stack(path: Path) -> np.ndarray:
    """Read all frames via fabio as a 3D stack."""
    with fabio.open(path) as f:
        if f.nframes == 1:
            return f.data[np.newaxis]
        return np.stack([f.get_frame(i).data for i in range(f.nframes)])


def _reject_if_processed_xdart(path: Path) -> None:
    """Raise :class:`ProcessedXdartInputError` if ``path`` is a processed xdart
    scan file.

    Such files store reduced data (``integrated_1d``/``integrated_2d`` are
    ndim>=2 NXData) and no raw detector frames — reading them as images
    would silently return an integrated-pattern stack.  Raw frames live in
    the original master; use ``io.read.get_raw_frame``.  Classification is the
    canonical schema/content test in :mod:`xrd_tools.io.processed_scan_id`
    (shared with the directory-watch NeXus resolver).
    """
    from xrd_tools.io.processed_scan_id import require_raw_input
    require_raw_input(path)


def _read_hdf5_frame(path: Path, frame: int, dataset_path: str | None = None, *, exact: bool = False) -> np.ndarray:
    """Read a single frame via raw h5py (fallback for non-Eiger HDF5)."""
    with h5py.File(path, "r") as f:
        from xrd_tools.io.processed_scan_id import require_raw_input
        require_raw_input(f)
        anchor = dataset_path or ""
        parent, _, name = anchor.rpartition("/")
        dataset = f[dataset_path] if dataset_path is not None else _find_hdf5_image_dataset(f)
        require_raw_input(dataset)
        if exact:
            from xrd_tools.io.nexus import NexusImageStack
            if not anchor:
                anchor = dataset.name
                parent, _, name = anchor.rpartition("/")
            paths = [anchor]
            if name.startswith("data_") and len(name) == 11 and name[5:].isdigit():
                paths = [f"{parent}/{key}" for key in sorted(f[parent or "/"]) if
                         key.startswith("data_") and len(key) == 11 and key[5:].isdigit()]
            with NexusImageStack(f, paths) as stack:
                return np.asarray(stack[frame])
        if dataset.ndim == 2:
            return dataset[:]
        return dataset[frame]


def _read_hdf5_stack(path: Path) -> np.ndarray:
    """Read all frames via raw h5py (fallback for non-Eiger HDF5)."""
    with h5py.File(path, "r") as f:
        return _find_hdf5_image_dataset(f)[:]


def _read_raw_binary(
    path: Path,
    shape: tuple[int, int],
    dtype: str = "int32",
    header_skip: int = 0,
    *,
    stream=None,
) -> np.ndarray:
    """
    Read a raw binary detector dump (no fabio support needed).

    Parameters
    ----------
    path : Path
        Raw binary file.
    shape : (rows, cols)
        Detector pixel dimensions.
    dtype : str
        NumPy dtype string.
    header_skip : int
        Bytes to skip before pixel data.
    stream : binary file, optional
        A caller-owned, already qualified descriptor. The caller closes it.
    """
    from contextlib import nullcontext

    dtype_value = np.dtype(dtype)
    expected_bytes = int(shape[0]) * int(shape[1]) * dtype_value.itemsize
    opened = open(path, "rb") if stream is None else nullcontext(stream)
    with opened as fh:
        fh.seek(header_skip)
        payload = fh.read(expected_bytes + 1)
    if len(payload) != expected_bytes:
        raise ValueError("raw detector payload does not match the exact shape")
    arr = np.frombuffer(payload, dtype=dtype_value)
    return arr.reshape(shape)


def _resolvable_children(grp: h5py.Group):
    """Iterate ``(name, object)`` pairs, skipping broken links.

    ``Group.items()`` dereferences every child eagerly, so ONE dangling
    external link (the mid-transfer window of a normal acquisition) aborts
    the whole search with a bare KeyError.  Skipping lets the canonical
    dangling-link check at the end of :func:`_find_hdf5_image_dataset`
    classify the file as provisional instead (NXS-LINK-1).
    """
    for name in grp:
        try:
            item = grp[name]
        except KeyError:
            continue
        if isinstance(item, (h5py.Group, h5py.Dataset)):
            from xrd_tools.io.processed_scan_id import require_raw_input
            require_raw_input(item)
        yield name, item


def _find_hdf5_image_dataset(f: h5py.File) -> h5py.Dataset:
    """Locate the image dataset inside an HDF5/NeXus file.

    Search order:

    1. Well-known fixed paths (NeXus and common beamline conventions).
    2. NXdata groups found via ``NX_class`` attributes — look for a
       dataset whose ``signal`` attribute marks the default data, or
       pick the first 2-D+ dataset.
    3. NXdetector groups — ``/entry/**/NXdetector/data``.
    4. Fallback: the largest 2-D+ dataset anywhere in the file.
    """
    # --- 0. Reject processed xdart v2 files ---------------------------------
    # A processed scan file stores *reduced* data (integrated_1d/2d are
    # NXData with ndim>=2), not raw detector frames — without this guard the
    # search below would return ``integrated_1d`` (shape (N, n_q)) and the
    # caller would display an integrated-pattern stack as if it were an
    # image.  Raw frames for such a file live in the original detector
    # master; use ``xrd_tools.io.read.get_raw_frame`` (it resolves the
    # per-frame source pointer) instead.  Same canonical classifier as the
    # directory-watch NeXus resolver (xrd_tools.io.processed_scan_id).
    from xrd_tools.io.processed_scan_id import require_raw_input
    require_raw_input(f)

    # --- 0b. Reject unsupported detector rank (NXS-DIM-1) -------------------
    # Same canonical-location rank gate as the NeXus finder, so a rank-4
    # detector signal is rejected identically on every route instead of being
    # returned by the >=2-D arms below.
    from xrd_tools.io.nexus import (
        _reject_unsupported_detector_rank,
        _resolved_entry_name,
        UnresolvedSourceLinkError,
        UnsupportedDetectorRankError,
        _dangling_detector_links,
    )
    nx_entry = _resolved_entry_name(f, "entry")
    _reject_unsupported_detector_rank(f, nx_entry)

    # --- 1. Fixed candidate paths -------------------------------------------
    _FIXED_PATHS = (
        "/entry/data/data",
        "/entry/instrument/detector/data",
        "/entry/instrument/detector/data_000001",
        "/entry/measurement/data",
        "/entry/data",
        "/data",
        "/entry/instrument/pilatus/data",
        "/entry/instrument/eiger/data",
    )
    for candidate in _FIXED_PATHS:
        # get() answers None for a missing path AND for a broken link
        # (membership would answer True for the latter and getitem would
        # raise a bare KeyError — the NXS-LINK-1 escape).
        obj = f.get(candidate)
        if isinstance(obj, h5py.Dataset):
            require_raw_input(obj)
        if isinstance(obj, h5py.Dataset) and 2 <= obj.ndim <= 3:
            return obj  # type: ignore[return-value]

    # --- 1b. Bluesky / apstools NXWriter detector marker ---------------------
    # Bluesky points the NXdata ``@signal`` at a scalar counter, so the image
    # pixels are flagged ``@signal_type='detector'`` instead.  Prefer that
    # explicit marker BEFORE the generic ``@signal`` search below (which would
    # otherwise latch onto the counter / miss the image).
    from xrd_tools.io.bluesky_nexus import find_detector_signal_dataset
    det = find_detector_signal_dataset(f)
    if det is not None:
        require_raw_input(det)
        if det.ndim > 3:
            raise UnsupportedDetectorRankError(
                f"{det.name} has rank {det.ndim}; detector data must be 2-D "
                f"(one frame) or 3-D (a stack)"
            )
        return det  # type: ignore[return-value]

    # --- 2. NXdata groups (signal attribute) ---------------------------------
    def _search_nxdata(grp: h5py.Group) -> h5py.Dataset | None:
        for name, item in _resolvable_children(grp):
            nx_class = item.attrs.get("NX_class", b"")
            if isinstance(nx_class, bytes):
                nx_class = nx_class.decode("utf-8", errors="replace")
            if nx_class == "NXdata" and isinstance(item, h5py.Group):
                signal_name = item.attrs.get("signal", None)
                if signal_name is not None:
                    if isinstance(signal_name, bytes):
                        signal_name = signal_name.decode("utf-8", errors="replace")
                    # get(): membership answers True for a dangling link and
                    # getitem then raises a bare KeyError (NXS-LINK-1).
                    ds = item.get(signal_name)
                    if isinstance(ds, h5py.Dataset):
                        require_raw_input(ds)
                    if isinstance(ds, h5py.Dataset) and 2 <= ds.ndim <= 3:
                        return ds  # type: ignore[return-value]
                # No signal attribute — pick first 2-D/3-D dataset
                for sub_name, sub_item in _resolvable_children(item):
                    if isinstance(sub_item, h5py.Dataset) and 2 <= sub_item.ndim <= 3:
                        return sub_item  # type: ignore[return-value]
            # Recurse into subgroups
            if isinstance(item, h5py.Group):
                result = _search_nxdata(item)
                if result is not None:
                    return result
        return None

    nxdata_result = _search_nxdata(f)
    if nxdata_result is not None:
        return nxdata_result

    # --- 3. NXdetector groups ------------------------------------------------
    def _search_nxdetector(grp: h5py.Group) -> h5py.Dataset | None:
        for name, item in _resolvable_children(grp):
            nx_class = item.attrs.get("NX_class", b"")
            if isinstance(nx_class, bytes):
                nx_class = nx_class.decode("utf-8", errors="replace")
            if nx_class == "NXdetector" and isinstance(item, h5py.Group):
                # get(): a dangling 'data' link answers membership True but
                # getitem raises a bare KeyError (NXS-LINK-1).
                ds = item.get("data")
                if isinstance(ds, h5py.Dataset):
                    require_raw_input(ds)
                    if ds.ndim > 3:
                        raise UnsupportedDetectorRankError(
                            f"{ds.name} has rank {ds.ndim}; detector data "
                            f"must be 2-D (one frame) or 3-D (a stack)"
                        )
                    return ds  # type: ignore[return-value]
            if isinstance(item, h5py.Group):
                result = _search_nxdetector(item)
                if result is not None:
                    return result
        return None

    nxdet_result = _search_nxdetector(f)
    if nxdet_result is not None:
        return nxdet_result

    # --- 3b. Dangling canonical detector link: provisional, BEFORE the ------
    # largest-dataset rummage.  A real Dectris master carries 2-D auxiliary
    # datasets (pixel_mask, flatfield) next to its not-yet-landed data link;
    # falling through would return one of those as "the image" and classify a
    # mid-transfer master READY while the descriptor says IN_PROGRESS
    # (NXS-LINK-1).
    dangling = _dangling_detector_links(f, nx_entry)
    if dangling:
        raise UnresolvedSourceLinkError(
            f"detector data link(s) {dangling} in {f.filename} do not "
            f"resolve yet (target not landed); container is still being "
            f"written"
        )

    # --- 4. Fallback: largest ≥2-D dataset -----------------------------------
    found: dict[str, h5py.Dataset] = {}

    def _visitor(name: str, obj: object) -> None:
        if isinstance(obj, h5py.Dataset):
            require_raw_input(obj)
        if isinstance(obj, h5py.Dataset) and 2 <= obj.ndim <= 3:
            found[name] = obj  # type: ignore[assignment]

    f.visititems(_visitor)
    if not found:
        raise ValueError(f"No 2-D+ dataset found in {f.filename}")
    return max(found.values(), key=lambda d: d.size)
