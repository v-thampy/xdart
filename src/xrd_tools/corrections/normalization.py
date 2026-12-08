"""
Monitor normalization and intensity scaling helpers, and each frame's beam divisor
(``frame_divisors``: monitor, foil transmission, exposure), the one owner the Stitch
and RSM operations apply.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import PurePath

import numpy as np

logger = logging.getLogger(__name__)


def normalize_monitor(
    image: np.ndarray,
    monitor: float,
    reference: float = 1.0,
) -> np.ndarray:
    """
    Normalize an image by a monitor count (e.g. ion-chamber *i1*).

    Scales the image by ``reference / monitor``, so that all images from a
    scan are comparable as if measured at the same beam flux.

    Parameters
    ----------
    image : ndarray
        Input detector image.
    monitor : float
        Measured monitor count for this exposure.
    reference : float, optional
        Target monitor value to normalize to.  All images in a series should
        use the same ``reference``.  Default is ``1.0``.

    Returns
    -------
    np.ndarray
        Normalized image in ``float64``.  If ``monitor <= 0``, a warning is
        emitted and the original image (cast to ``float64``) is returned
        unchanged.
    """
    out = np.asarray(image, dtype=float)
    if float(monitor) <= 0.0:
        logger.warning(
            "normalize_monitor: monitor value %g is <= 0; returning image unchanged.",
            monitor,
        )
        return out.copy()
    return out * (float(reference) / float(monitor))


def normalize_time(
    image: np.ndarray,
    exposure_time: float,
    reference_time: float = 1.0,
) -> np.ndarray:
    """
    Normalize an image by exposure time.

    Scales the image by ``reference_time / exposure_time`` so that images
    taken with different exposure times can be compared on a counts-per-second
    basis.

    Parameters
    ----------
    image : ndarray
        Input detector image.
    exposure_time : float
        Exposure time (in any consistent unit, e.g. seconds) for this image.
    reference_time : float, optional
        Target exposure time to normalize to.  Default is ``1.0``.

    Returns
    -------
    np.ndarray
        Time-normalized image in ``float64``.  If ``exposure_time <= 0``, a
        warning is emitted and the original image (cast to ``float64``) is
        returned unchanged.
    """
    out = np.asarray(image, dtype=float)
    if float(exposure_time) <= 0.0:
        logger.warning(
            "normalize_time: exposure_time %g is <= 0; returning image unchanged.",
            exposure_time,
        )
        return out.copy()
    return out * (float(reference_time) / float(exposure_time))


def normalize_stack(
    images: np.ndarray | list[np.ndarray],
    monitors: np.ndarray | Sequence[float],
    reference: float | None = None,
) -> list[np.ndarray]:
    """
    Normalize each image in a stack by its corresponding monitor count.

    This is the standard pre-processing step before multi-geometry stitching
    (:func:`~xrd_tools.integrate.multi.stitch_1d`): each image may have
    been measured with a different beam flux, so dividing by the per-image
    monitor count and multiplying by a common ``reference`` places all images
    on the same intensity scale.

    Parameters
    ----------
    images : ndarray (3-D) or list of ndarray
        Per-frame detector images.  A 3-D array ``(n_frames, ny, nx)`` is
        accepted as well as a list of 2-D arrays.
    monitors : array-like of float
        Per-frame monitor counts.  Must have the same length as ``images``.
    reference : float or None, optional
        Common reference monitor value.  If ``None``, the mean of all
        ``monitors`` values is used.

    Returns
    -------
    list of np.ndarray
        Normalized images in ``float64``, one per input frame.

    Raises
    ------
    ValueError
        If ``len(images) != len(monitors)``.
    """
    if isinstance(images, np.ndarray):
        if images.ndim == 3:
            img_list: list[np.ndarray] = [images[i] for i in range(images.shape[0])]
        elif images.ndim == 2:
            img_list = [images]
        else:
            raise ValueError(
                f"images ndarray must be 2D or 3D, got shape {images.shape}"
            )
    else:
        img_list = [np.asarray(im, dtype=float) for im in images]

    mon_arr = np.asarray(monitors, dtype=float)
    if mon_arr.shape != (len(img_list),):
        raise ValueError(
            f"monitors length {mon_arr.shape} != number of images {len(img_list)}"
        )

    ref = float(np.mean(mon_arr)) if reference is None else float(reference)

    return [normalize_monitor(img, mon, reference=ref) for img, mon in zip(img_list, mon_arr)]


def scale_to_range(
    intensity: np.ndarray,
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> np.ndarray:
    """
    Linearly scale an intensity array to a target ``[vmin, vmax]`` range.

    ``NaN`` values are ignored when determining the data extremes.  The
    output preserves ``NaN`` pixels.

    Parameters
    ----------
    intensity : ndarray
        Input intensity array (1-D or 2-D).
    vmin : float, optional
        Lower bound of the output range.  Default ``0.0``.
    vmax : float, optional
        Upper bound of the output range.  Default ``1.0``.

    Returns
    -------
    np.ndarray
        Scaled array in ``float64``.  Returns a copy of the input cast to
        ``float64`` and otherwise unchanged if the data range is zero.
    """
    out = np.asarray(intensity, dtype=float)
    data_min = float(np.nanmin(out))
    data_max = float(np.nanmax(out))
    data_range = data_max - data_min
    if data_range == 0.0:
        logger.warning("scale_to_range: data range is zero; returning image unchanged.")
        return out.copy()
    return (out - data_min) / data_range * (float(vmax) - float(vmin)) + float(vmin)


#: The column in which the newer filter controls record each point's transmission
#: (NORMALIZATION-TRANSM-1229): a scan that records it uses it instead of its foil codes.
TRANSMISSION_COLUMN = "transm"


class BeamNormalizationRefused(ValueError):
    """A frame's monitor, foil status, transmission or exposure that cannot be admitted.
    ``code`` is the stable refusal code a calling operation reports as its own."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def _foil_codes(foil_status) -> np.ndarray:
    foil = np.asarray(foil_status, dtype=np.float64)
    if not np.all(np.isfinite(foil)) or not np.all(foil == np.floor(foil)):
        raise BeamNormalizationRefused(
            "FOIL_STATUS_INVALID", "foil status must be finite integral values")
    if np.any((foil < 0) | (foil > 9999)):
        raise BeamNormalizationRefused(
            "FOIL_STATUS_INVALID", "foil status must be between 0 and 9999")
    return foil.astype(np.int64)


def _transmission(codes: np.ndarray, absorption_lengths) -> np.ndarray:
    # the code's four decimal digits, thousands first, each its foil's multiplicity
    digits = np.column_stack(
        (codes // 1000, (codes // 100) % 10, (codes // 10) % 10, codes % 10))
    # one code at a time, as the notebook's foil_to_factor: a matrix product adds the four
    # terms in another order on x86 Linux, one bit off in the exponent
    lengths = np.asarray(absorption_lengths, dtype=np.float64)
    if digits.shape[0] == 0:
        # Keep the former shape refusal even when no row reaches the per-code dot.
        return np.exp(-(digits @ lengths))
    unique, frame_row = np.unique(digits, axis=0, return_inverse=True)
    per_code = np.array([np.exp(-np.dot(lengths, row)) for row in unique], dtype=np.float64)
    return per_code[frame_row.reshape(-1)]


def _absorption_lengths(value) -> np.ndarray:
    lengths = np.asarray(value, dtype=np.float64)
    if lengths.shape != (4,) or not np.all(np.isfinite(lengths)) or np.any(lengths < 0):
        raise ValueError("foil absorption lengths must be four finite non-negative numbers")
    return lengths


def foil_transmission(foil_status, absorption_lengths) -> np.ndarray:
    """Each frame's transmission through its foils, as the RSM notebook's
    ``foil_to_factor``: the status code's four digits (thousands first) count the foils
    of each absorption length in the beam, and the transmission is
    ``exp(-sum(digit * length))``. Unlike the notebook, a non-integral code is refused
    rather than truncated, and so is a negative one or one above 9999
    (``BeamNormalizationRefused``)."""
    lengths = _absorption_lengths(absorption_lengths)
    transmission = _transmission(_foil_codes(foil_status), lengths)
    if not np.all(np.isfinite(transmission)) or np.any(transmission <= 0):
        raise BeamNormalizationRefused(
            "TRANSMISSION_INVALID", "foil transmission is non-finite or non-positive")
    return transmission


def frame_divisors(
    frame_count: int,
    *,
    monitor=None,
    foil=None,
    exposure=None,
    absorption_lengths=None,
    transmission=None,
) -> np.ndarray:
    """Each frame's finite positive beam divisor: the product of the factors given.

    - ``monitor``: a monitor's counts (one after the foils already includes their
      attenuation; one before them is given with ``foil``).
    - ``foil`` with ``absorption_lengths``: the foils' transmission
      (``foil_transmission``).
    - ``transmission``: a recorded transmission (the ``transm`` column), given
      instead of ``foil`` and ``absorption_lengths``; it takes their place in the
      product and in the refusals, and must be finite, positive and at most 1.
    - ``exposure``: the counting time in seconds. Never with a monitor, which
      already counts over it.

    No factor: ones. A frame's signal is divided by its divisor. The refusals
    (``BeamNormalizationRefused``) are checked in a fixed order: the arrays' shape,
    the foil status, the exposure, the monitor, then the transmission and the
    divisor. RSM's foil/exposure divisors are this function's, byte for byte.
    """
    if type(frame_count) is not int or frame_count < 1:
        raise ValueError("frame count must be a positive exact integer")
    if monitor is not None and exposure is not None:
        raise ValueError("an exposure is never combined with a monitor, which already counts over it")
    if (foil is None) is not (absorption_lengths is None):
        raise ValueError("foil status and absorption lengths are given together")
    if transmission is not None and foil is not None:
        raise ValueError("a recorded transmission is given instead of the foil status")
    lengths = None if absorption_lengths is None else _absorption_lengths(absorption_lengths)
    arrays = {name: np.asarray(value, dtype=np.float64)
              for name, value in (("monitor", monitor), ("foil", foil), ("transmission", transmission),
                                  ("exposure", exposure))
              if value is not None}
    if not arrays:
        result = np.ones(frame_count, dtype=np.float64)
        result.setflags(write=False)
        return result
    if any(value.shape != (frame_count,) for value in arrays.values()):
        raise BeamNormalizationRefused(
            "NORMALIZATION_METADATA_SHAPE_INVALID",
            "normalization metadata does not match frame membership")
    codes = None if foil is None else _foil_codes(arrays["foil"])
    if exposure is not None and (
            not np.all(np.isfinite(arrays["exposure"])) or np.any(arrays["exposure"] <= 0)):
        raise BeamNormalizationRefused(
            "EXPOSURE_INVALID", "exposure seconds must be finite and strictly positive")
    if monitor is not None and (
            not np.all(np.isfinite(arrays["monitor"])) or np.any(arrays["monitor"] <= 0)):
        raise BeamNormalizationRefused(
            "INVALID_MONITOR_VALUE", "monitor values must be finite and strictly positive")
    if transmission is not None:
        transmission = arrays["transmission"]
        if not np.all(np.isfinite(transmission)) or np.any(transmission <= 0) or np.any(transmission > 1):
            raise BeamNormalizationRefused(
                "TRANSMISSION_INVALID", "a recorded transmission must be finite, positive and at most 1")
    elif codes is not None:
        transmission = _transmission(codes, lengths)
    factors = [value for value in (arrays.get("monitor"), transmission, arrays.get("exposure"))
               if value is not None]
    divisors = factors[0]
    for value in factors[1:]:
        divisors = divisors * value
    if codes is not None and (
            not np.all(np.isfinite(transmission)) or np.any(transmission <= 0)):
        raise BeamNormalizationRefused(
            "TRANSMISSION_INVALID", "foil transmission is non-finite or non-positive")
    if not np.all(np.isfinite(divisors)) or np.any(divisors <= 0):
        names = "/".join(name for name in ("monitor", "foil", "transmission", "exposure") if name in arrays)
        raise BeamNormalizationRefused(
            "NORMALIZATION_DIVISOR_INVALID", f"{names} divisor is non-finite or non-positive")
    result = np.array(divisors, dtype=np.float64, copy=True, order="C")
    result.setflags(write=False)
    return result


def records_transmission(names, column: str = TRANSMISSION_COLUMN) -> bool:
    """Whether a scan records its transmission: its ordered physical column names (a SPEC scan's
    ``#L`` labels, a NeXus entry's per-frame columns, a live point's columns; never a scan-start
    motor's, which a flattened metadata mapping lays under them) hold ``column`` exactly once.
    Exact names, never values (a composite source pads a member's missing column with NaN). Two
    or more refuse (``TRANSMISSION_COLUMN_AMBIGUOUS``): which one is the transmission is unknown.
    None (a scan whose own columns are unknown) refuses ``TRANSMISSION_COLUMNS_UNKNOWN`` rather
    than guess from its joined names."""
    if names is None:
        raise BeamNormalizationRefused(
            "TRANSMISSION_COLUMNS_UNKNOWN", f"the scan's own columns are unknown, so whether it records {column!r} is too")
    count = sum(1 for name in names if name == column)
    if count > 1:
        raise BeamNormalizationRefused(
            "TRANSMISSION_COLUMN_AMBIGUOUS", f"the scan records {count} columns named {column!r}")
    return count == 1


def source_column_names(source):
    """Look up a frame's physical column names, reading each source's inventory once."""
    from xrd_tools.sources.composite import CompositeFrameSource

    if isinstance(source, CompositeFrameSource):
        members = {id(member): source_column_names(member) for member in source.members}

        def names_for_frame(index):
            member, label = source.member_frame(index)
            return members[id(member)](label)

        return names_for_frame

    names = getattr(source, "physical_metadata_column_names", None)
    if names is None:
        raw = getattr(source, "physical_metadata_columns", None)
        raw = raw() if callable(raw) else raw
        names = None if raw is None else tuple(str(item[0]) for item in raw)
    return lambda _label: names


def frame_transmission(source, label, names, metadata, column: str) -> float | None:
    """Read the frame's recorded value, including a NeXus scanned positioner.

    A known physical inventory takes precedence over the flattened row.
    Raw NeXus sources include scanned positioners in their complete frame row.
    """
    if not records_transmission(tuple(metadata) if names is None else names, column):
        return None
    try:
        if column not in metadata:
            metadata = source.frame_for(label).metadata
        return float(metadata[column])
    except (KeyError, TypeError, ValueError) as error:
        raise BeamNormalizationRefused("TRANSMISSION_INVALID",
                                       f"recorded transmission {column!r} is unavailable") from error


def scan_words(key) -> str:
    """A SPEC scan in the status: "scan 12" for its first occurrence (12.1), "scan 12.2" for a
    later one."""
    text = str(key)
    number, dot, occurrence = text.partition(".")
    return f"scan {number}" if not dot or occurrence == "1" else f"scan {text}"


def entry_words(entry) -> str:
    """A NeXus member in the status: its entry."""
    return f"entry {entry}"


def distinct_words(members) -> tuple[str, ...]:
    """Each ``(source name, words)`` member's words, with its source's name first only when
    another source has a member of the same words ("a scan 1", "b scan 1")."""
    members = tuple((str(source), str(words)) for source, words in members)
    sources: dict[str, set[str]] = {}
    for source, words in members:
        sources.setdefault(words, set()).add(source)
    return tuple(words if len(sources[words]) == 1 else f"{source} {words}" for source, words in members)


def transmission_sources(recorded, coded, foil_column) -> str:
    """The status's words for where each scan's transmission came from, one owner for Stitch and
    RSM: "Transmission from transm: scan 1, scan 2; from the foil codes in foil status: scan 3".
    Empty when no scan records the column, so the status keeps the words it had."""
    recorded, coded = tuple(recorded), tuple(coded)
    if not recorded:
        return ""
    text = f"Transmission from {TRANSMISSION_COLUMN}: " + ", ".join(recorded)
    return text + (f"; from the foil codes in {foil_column}: " + ", ".join(coded) if coded else "")


def transmission_phrase(members) -> str:
    """``transmission_sources`` over a run's members, one owner for Stitch's and RSM's status: each
    ``(source path, words, recorded, foil column)`` member (an output's ``stitch_transmission_members`` or
    ``rsm_transmission_members``) once per distinct source path and words, in first order, its file named only
    when another file has a member of the same words. Empty when none recorded its transmission."""
    distinct: dict[tuple[str, str], tuple[bool, str]] = {}
    for source, words, recorded, foil_column in members:
        distinct.setdefault((str(source), str(words)), (bool(recorded), str(foil_column)))
    keys = tuple(distinct)
    labels = tuple((PurePath(source).name, words) for source, words in keys)
    counts = Counter(labels)
    named = distinct_words((source if counts[label] > 1 else label[0], words)
                           for (source, words), label in zip(keys, labels, strict=True))
    coded = tuple((name, distinct[key][1]) for name, key in zip(named, keys) if not distinct[key][0])
    return transmission_sources((name for name, key in zip(named, keys) if distinct[key][0]),
                                (name for name, _foil in coded), coded[0][1] if coded else "")


__all__ = [
    "BeamNormalizationRefused",
    "TRANSMISSION_COLUMN",
    "distinct_words",
    "entry_words",
    "foil_transmission",
    "frame_divisors",
    "frame_transmission",
    "records_transmission",
    "scan_words",
    "source_column_names",
    "transmission_phrase",
    "transmission_sources",
    "normalize_monitor",
    "normalize_stack",
    "normalize_time",
    "scale_to_range",
]
