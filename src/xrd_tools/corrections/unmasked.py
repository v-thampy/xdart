"""Bounding boxes and coordinate reductions for unmasked detector pixels."""

import numpy as np


def _mask_region(mask, region):
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.bool_:
        raise TypeError("detector mask must be a two-dimensional boolean array")
    if type(region) is not tuple or len(region) != 4 or any(type(bound) is not int for bound in region):
        raise TypeError("detector region must be four integer slice bounds")
    row0, row1, _ = slice(*region[:2]).indices(mask.shape[0])
    col0, col1, _ = slice(*region[2:]).indices(mask.shape[1])
    return mask[row0:row1, col0:col1], (row0, row1, col0, col1)


def unmasked_box(mask, region):
    """Return the smallest detector slice covering all kept pixels within the region."""
    selected, (row0, row1, col0, col1) = _mask_region(mask, region)
    rows = np.flatnonzero(~np.all(selected, axis=1))
    if not rows.size:
        raise ValueError("the Mask File masks every pixel in the detector region")
    columns = np.flatnonzero(~np.all(selected, axis=0))
    box = (row0 + int(rows[0]), row0 + int(rows[-1]) + 1,
           col0 + int(columns[0]), col0 + int(columns[-1]) + 1)
    return region if box == (row0, row1, col0, col1) else box


def unmasked_pixels(mask, box):
    """Return a read-only selection of kept pixels, or None when the entire box is kept."""
    selected, _bounds = _mask_region(mask, box)
    if not np.any(selected):
        return None
    keep = np.logical_not(selected)
    keep.setflags(write=False)
    return keep


def unmasked_extent(values, keep):
    """Reduce all leading dimensions and the selected detector pixels without gathering a copy."""
    values = np.asarray(values)
    if keep is None:
        return np.min(values), np.max(values)
    if keep.dtype != np.bool_ or keep.ndim != 2 or keep.shape != values.shape[-2:]:
        raise ValueError("kept pixels must match the last two coordinate dimensions")
    if not np.any(keep) or not values.size:
        raise ValueError("no unmasked detector coordinates remain")
    if values.dtype.kind in "iu":
        limits = np.iinfo(values.dtype)
        high, low = limits.max, limits.min
    elif values.dtype.kind == "b":
        high, low = True, False
    else:
        high, low = np.inf, -np.inf
    return np.min(values, where=keep, initial=high), np.max(values, where=keep, initial=low)
