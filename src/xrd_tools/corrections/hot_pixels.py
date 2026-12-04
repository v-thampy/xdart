"""A scan's hot pixels, found frame by frame: one owner for RSM, Stitch and the direct-beam check.

HOT-PIXEL-MASK-1229 (maintainer, 2026-12-03): mask a pixel that, in at least 90 % of a scan's frames, is above the
hot-pixel cutoff and more than ten times brighter than every neighbour. A pixel exactly unchanged and above the cutoff
in every frame is masked too (RSM's All-frame hot rule before 1.2.29, which this extends). Nothing is masked before
two frames: one frame cannot tell a stuck pixel from a sharp feature. Frames are the caller's values (counts plus any
Offset, before normalization); NaN marks an invalid pixel, which is never hot and is no one's neighbour. The
direct-beam check uses the isolated part alone (``exact=False``): there a stationary beam is unchanged too.
"""
from __future__ import annotations

import numpy as np

#: The rule's name in records; RSM's earlier exact-only rule was ``exact-all-selected-frames-static-hot-v1``.
HOT_PIXEL_RULE = "isolated-90-percent-or-exact-all-frames-hot-v2"
#: The cutoff a page starts with (RSM's All-frame hot default since 1.2.0).
DEFAULT_HOT_PIXEL_CUTOFF = 100.0
#: Bytes a pixel the evidence holds with the exact rule (first frame, flag, frame count), and at most while it adds a
#: frame (the neighbour test and a comparison; ``probe/hot_cost.py`` measured 10.0): memory plans charge both.
HOT_PIXEL_STATE_BYTES = 13
HOT_PIXEL_ADD_BYTES = 11

_NEIGHBOURS = tuple((dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc)


def isolated_hot_pixels(frame, cutoff: float) -> np.ndarray:
    """One frame's pixels above ``cutoff`` and more than ten times each finite 8-neighbour, each neighbour read as one
    shifted view of the frame: about 12 ms and 10 bytes a pixel on an Eiger 4M frame (``probe/hot_cost.py``)."""
    values = np.asarray(frame, dtype=float)
    height, width = values.shape
    brightest = np.full(values.shape, -np.inf)
    for dr, dc in _NEIGHBOURS:
        target = brightest[max(-dr, 0):height - max(dr, 0), max(-dc, 0):width - max(dc, 0)]
        np.fmax(target, values[max(dr, 0):height - max(-dr, 0), max(dc, 0):width - max(-dc, 0)], out=target)
    brightest *= 10  # a NaN neighbour was skipped (fmax); with none valid, -inf
    return (values > cutoff) & (values > brightest)


class HotPixelEvidence:
    """One scan's evidence, a frame at a time; ``mask()`` is the rule's mask so far (Live builds it up as frames
    arrive). Holds a frame count per pixel and, for the exact rule, the first frame (float64) and a flag: 13 bytes a
    pixel (4 with ``exact=False``), plus about 10 a pixel while a frame is added."""

    __slots__ = ("cutoff", "exact", "frames", "_first", "_exact", "_isolated")

    def __init__(self, cutoff: float, *, exact: bool = True) -> None:
        cutoff = float(cutoff)
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("the hot-pixel cutoff must be finite and positive")
        self.cutoff = cutoff
        self.exact = bool(exact)
        self.frames = 0
        self._first = self._exact = self._isolated = None

    def add(self, frame) -> None:
        values = np.asarray(frame, dtype=float)
        if values.ndim != 2:
            raise ValueError("a hot-pixel frame is 2-D")
        if self._isolated is None:
            if self.exact:
                self._first = np.array(values, dtype=float, copy=True, order="C")
                self._exact = values > self.cutoff
            self._isolated = np.zeros(values.shape, dtype=np.uint32)
        elif values.shape != self._isolated.shape:
            raise ValueError("a scan's hot-pixel frames share one shape")
        elif self.exact:
            self._exact &= values == self._first
        self._isolated += isolated_hot_pixels(values, self.cutoff)
        self.frames += 1

    @property
    def nbytes(self) -> int:
        return sum(item.nbytes for item in (self._first, self._exact, self._isolated) if item is not None)

    def mask(self) -> np.ndarray | None:
        """The pixels masked so far (a new array), or None before two frames."""
        if self.frames < 2:
            return None
        isolated = self._isolated >= -(-9 * self.frames // 10)
        return isolated | self._exact if self.exact else isolated


def hot_pixel_mask(frames, cutoff: float = DEFAULT_HOT_PIXEL_CUTOFF, *, exact: bool = True) -> np.ndarray | None:
    """The rule's mask over ``frames`` (an iterable of 2-D arrays), or None for fewer than two."""
    evidence = HotPixelEvidence(cutoff, exact=exact)
    for frame in frames:
        evidence.add(frame)
    return evidence.mask()


__all__ = [
    "DEFAULT_HOT_PIXEL_CUTOFF", "HOT_PIXEL_ADD_BYTES", "HOT_PIXEL_RULE", "HOT_PIXEL_STATE_BYTES", "HotPixelEvidence",
    "hot_pixel_mask", "isolated_hot_pixels",
]
