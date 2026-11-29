# xrd_tools/integrate/gid.py
"""
Grazing-incidence X-ray diffraction (GIXRD) integration via
``pyFAI.integrator.fiber.FiberIntegrator``.

Requires pyFAI >= 2025.01 (FiberIntegrator replaces pygix).

Key pyFAI behaviour notes
--------------------------
- ``integrate_fiber`` / ``integrate1d_fiber`` / ``integrate2d_fiber`` accept
  ``incident_angle``, ``tilt_angle`` (radians) and ``sample_orientation`` as
  keyword arguments.  These override the stored cache on every call.
  After each integration pyFAI rewrites ``fi._cache_parameters`` from its unit
  object, so ``fi.incident_angle`` is **unreliable** between calls.
  Solution: cache the angles on the ``FiberIntegrator`` instance as
  ``_gi_incident_angle``, ``_gi_tilt_angle``, and ``_gi_sample_orientation``,
  and re-inject them on every integration call.
- All angles stored / injected in **radians**; public functions accept degrees
  by default (``angle_unit="deg"``).

Parameter-name mapping (public API → pyFAI fiber API)
-----------------------------------------------------
    npt              → npt_ip = npt_oop  (same value for intermediate 2-D)
    npt_rad          → npt_ip            (in-plane = "radial" output axis)
    npt_azim         → npt_oop           (out-of-plane = "azimuthal" output)
    radial_range     → ip_range
    azimuth_range    → oop_range

Result-shape convention
-----------------------
pyFAI returns 2-D results with shape ``(npt_oop, npt_ip)``.  All 2-D helpers
transpose to ``(npt_ip, npt_oop) = (npt_rad, npt_azim)`` so that
``IntegrationResult2D.radial`` = in-plane axis and ``.azimuthal`` = OOP axis.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from xrd_tools.core.containers import PONI, IntegrationResult1D, IntegrationResult2D
from xrd_tools.integrate.detector_mask import mask_with_detector
from xrd_tools.integrate.calibration import poni_to_integrator

if TYPE_CHECKING:
    from pyFAI.integrator.fiber import FiberIntegrator

logger = logging.getLogger(__name__)

_DEFAULT_UNIT_IP = "qip_A^-1"
_DEFAULT_UNIT_OOP = "qoop_A^-1"

# Private attribute names used to persist GI geometry between calls
_ATTR_INC = "_gi_incident_angle"
_ATTR_TILT = "_gi_tilt_angle"
_ATTR_ORIENT = "_gi_sample_orientation"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _deg2rad_or_pass(value: float, angle_unit: str) -> float:
    return float(np.deg2rad(value)) if angle_unit == "deg" else float(value)


def _xrd_fiber_integrator_type() -> type[Any]:
    """Lazily build the project FiberIntegrator reset policy.

    pyFAI correctly invalidates all geometry arrays and integration engines
    when a GI angle changes, but its default reset also forces a process-wide
    ``gc.collect()``.  A metadata-driven scan can change angle every frame and
    serialize otherwise independent reduction workers in that global sweep.
    Keep the complete reset and bounded engine eviction while leaving object
    reclamation to Python's normal garbage collector.

    The import remains lazy because importing pyFAI can select a Qt binding;
    importing this headless-first module must not do that.
    """

    from xrd_tools.integrate._fiber import _XrdToolsFiberIntegrator

    return _XrdToolsFiberIntegrator


def _fiber_from_integrator(
    integrator: Any,
    *,
    incident_angle: float,
    tilt_angle: float = 0.0,
    sample_orientation: int = 1,
    angle_unit: str = "deg",
) -> FiberIntegrator:
    """Promote one accepted AI without dropping detector or parallax state.

    pyFAI 2026 ``Geometry.promote`` deep-copies the detector and its immutable
    geometry, but deliberately does not copy ``Geometry._parallax``.  Rebuild
    the enabled parallax object from the copied detector sensor and the exact
    promoted wavelength, then verify the complete effective projection before
    returning the GI integrator.
    """

    if integrator is None or not hasattr(integrator, "promote"):
        raise TypeError("GI promotion requires an accepted pyFAI integrator")
    source_config = integrator.detector.get_config()
    source_wavelength = integrator.wavelength
    source_parallax = integrator.parallax is not None
    try:
        fi = integrator.promote(_xrd_fiber_integrator_type())
    except Exception as exc:
        raise ImportError(
            "FiberIntegrator requires pyFAI >= 2025.01. "
            "Upgrade with: pip install -U pyFAI"
        ) from exc
    fi.auto_gc = False  # no pyFAI gc.collect() on each geometry change (CI-VIEWERS-HANG-128)
    if source_parallax:
        fi.enable_parallax()
    if (
        fi.detector.get_config() != source_config
        or fi.wavelength != source_wavelength
        or (fi.parallax is not None) is not source_parallax
    ):
        raise ValueError(
            "detector, wavelength, or parallax state did not survive GI promotion"
        )

    inc = _deg2rad_or_pass(incident_angle, angle_unit)
    tilt = _deg2rad_or_pass(tilt_angle, angle_unit)
    orient = int(sample_orientation)
    fi.reset_integrator(inc, tilt, orient)
    fi.USE_LEGACY_MASK_NORMALIZATION = False
    setattr(fi, _ATTR_INC, inc)
    setattr(fi, _ATTR_TILT, tilt)
    setattr(fi, _ATTR_ORIENT, orient)
    return fi


def _effective_gi_params(
    fi: FiberIntegrator,
    incident_angle: float | None,
    tilt_angle: float | None,
    sample_orientation: int | None,
) -> tuple[float, float, int]:
    """
    Return (incident_rad, tilt_rad, orientation) merging caller overrides with
    the cached values stored on *fi* by :func:`create_fiber_integrator`.

    Caller values are in **degrees** and are converted here.  Cache values are
    already in radians.  The cache is updated if new values are provided.
    """
    inc = float(getattr(fi, _ATTR_INC, 0.0))
    tilt = float(getattr(fi, _ATTR_TILT, 0.0))
    orient = int(getattr(fi, _ATTR_ORIENT, 1))

    if incident_angle is not None:
        inc = float(np.deg2rad(incident_angle))
        setattr(fi, _ATTR_INC, inc)
    if tilt_angle is not None:
        tilt = float(np.deg2rad(tilt_angle))
        setattr(fi, _ATTR_TILT, tilt)
    if sample_orientation is not None:
        orient = int(sample_orientation)
        setattr(fi, _ATTR_ORIENT, orient)

    return inc, tilt, orient


def _unit_str(unit: Any) -> str:
    return str(unit[0]) if isinstance(unit, tuple) else str(unit)


def _oriented_detector_xy(
    x: np.ndarray,
    y: np.ndarray,
    sample_orientation: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply pyFAI's documented EXIF detector orientation as pure array math."""
    so = int(sample_orientation)
    mappings = {
        1: (x, y),
        2: (-x, y),
        3: (-x, -y),
        4: (x, -y),
        5: (-y, -x),
        6: (-y, x),
        7: (y, x),
        8: (y, -x),
    }
    try:
        return mappings[so]
    except KeyError as exc:
        raise ValueError("sample_orientation must be between 1 and 8") from exc


def _xdart_exit_angle_horz_equation(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    wavelength: float | None = None,
    incident_angle: float = 0.0,
    tilt_angle: float = 0.0,
    sample_orientation: int = 1,
) -> np.ndarray:
    """Xdart's reflection-geometry horizontal exit coordinate.

    This is the explicit matrix form of the historical xdart/pyFAI-2025
    coordinate: orient the detector, pitch the outgoing ray toward the sample by
    positive incidence, then roll the horizon.  It is intentionally independent
    of pyFAI-2026's changed exit-angle equation.
    """
    del wavelength
    xo, yo = _oriented_detector_xy(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        sample_orientation,
    )
    z = np.asarray(z, dtype=float)
    ci, si = np.cos(incident_angle), np.sin(incident_angle)
    ct, st = np.cos(tilt_angle), np.sin(tilt_angle)
    pitched_y = ci * yo - si * z
    pitched_z = si * yo + ci * z
    rolled_x = ct * xo - st * pitched_y
    return np.arctan2(rolled_x, pitched_z)


def _xdart_exit_angle_vert_equation(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    wavelength: float | None = None,
    incident_angle: float = 0.0,
    tilt_angle: float = 0.0,
    sample_orientation: int = 1,
) -> np.ndarray:
    """Xdart physical alpha-f reconstructed from the stable q-oop product."""
    import pyFAI.units as U  # noqa: PLC0415
    from xrd_tools.corrections.grazing import (  # noqa: PLC0415
        physical_exit_angle_from_qoop,
    )

    q_oop_per_A = 0.1 * np.asarray(
        U.eq_qvert(
            x,
            y,
            z,
            wavelength=wavelength,
            incident_angle=incident_angle,
            tilt_angle=tilt_angle,
            sample_orientation=sample_orientation,
        ),
        dtype=float,
    )
    return physical_exit_angle_from_qoop(
        q_oop_per_A,
        incident_angle_rad=incident_angle,
        wavelength_m=wavelength,
    )


def _xdart_exit_angle_units(
    *,
    incident_angle: float,
    tilt_angle: float,
    sample_orientation: int,
    degrees: bool,
) -> tuple[Any, Any]:
    """Build private FiberUnits with the public historical unit names."""
    from pyFAI.units import UnitFiber  # noqa: PLC0415

    suffix = "deg" if degrees else "rad"
    scale = 180.0 / np.pi if degrees else 1.0
    symbol = "degree" if degrees else "rad"
    common = {
        "scale": scale,
        "incident_angle": incident_angle,
        "tilt_angle": tilt_angle,
        "sample_orientation": sample_orientation,
        "positive": False,
        "unit_symbol": symbol,
    }
    horizontal = UnitFiber(
        f"exit_angle_horz_{suffix}",
        label=f"Horizontal exit angle ({symbol})",
        equation=_xdart_exit_angle_horz_equation,
        short_name=f"exitangle_horz_{suffix}",
        **common,
    )
    vertical = UnitFiber(
        f"exit_angle_vert_{suffix}",
        label=f"Physical vertical exit angle ({symbol})",
        equation=_xdart_exit_angle_vert_equation,
        short_name=f"exitangle_vert_{suffix}",
        **common,
    )
    return horizontal, vertical


class RefractedUnits(NamedTuple):
    """One film's private refracted fiber units (DESIGN §3.5)."""

    q_oop: Any
    q_total: Any
    chi_gi: Any


#: Pixels per block of the refraction shift's arithmetic (its temporaries stay a few MB whatever the detector).
_REFRACTION_BLOCK_PIXELS = 1 << 18


def _refraction_tag(delta: float, beta: float) -> str:
    import hashlib  # noqa: PLC0415
    return "r" + hashlib.sha256(repr((float(delta), float(beta))).encode("ascii")).hexdigest()[:16]


def refracted_fiber_units(delta: float, beta: float, *, radial_unit: str = "A^-1",
                          polar_degrees: bool = True) -> RefractedUnits:
    """Private refracted FiberUnits for a film of index 1 - delta + i beta: q_oop', |q|' and chi_GI'.

    Each is the stock unit's own array (pyFAI's evaluation, bit for bit) plus the refraction shift of its normal
    component, k0 [Re q1(ai) - sin ai + Re q1(af) - sin af] with k0 from the mapping wavelength pyFAI passes; the
    signed in-plane component is kept and |q|' and chi_GI' are formed from it and q_oop'. The shift is exactly zero for
    delta = beta = 0, and zero below the horizon (those pixels are masked for a refracted output). The optics digest
    sits before the units suffix, so it joins pyFAI's ``Unit.space`` cache key: two films never share an array.
    """
    from pyFAI.units import UnitFiber, get_unit_fiber  # noqa: PLC0415

    from xrd_tools.corrections.grazing import refracted_normal_sine  # noqa: PLC0415
    from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK  # noqa: PLC0415
    delta, beta = float(delta), float(beta)
    tag = _refraction_tag(delta, beta)
    suffix = "A^-1" if radial_unit == "A^-1" else "nm^-1"
    q_scale = 0.1 if suffix == "A^-1" else 1.0

    def stock(name, incident_angle, tilt_angle, sample_orientation):
        return get_unit_fiber(name, incident_angle=float(incident_angle), tilt_angle=float(tilt_angle),
                              sample_orientation=int(sample_orientation))

    def evaluate(unit, x, y, z, wavelength):  # a stock unit's compiled NumExpr formula, never shared across threads
        with PYFAI_NUMEXPR_LOCK:
            return unit.equation(x, y, z, wavelength)

    def shift_of(q_oop_nm, wavelength, incident_angle, tilt_angle):
        k0 = 2.0 * np.pi / (float(wavelength) * 1.0e9)  # per nm, from the mapping wavelength
        si = float(np.sin(incident_angle) * np.cos(tilt_angle))
        sf = np.asarray(q_oop_nm, dtype=np.float64) / k0 - si
        shift = np.zeros(np.shape(sf), dtype=np.float64)
        up = sf > 0.0
        if np.any(up):
            shift[up] = refracted_normal_sine(sf[up], delta, beta) - sf[up]
        shift += float(refracted_normal_sine(si, delta, beta)) - si
        shift *= k0
        return shift

    def blocks(shape):
        if not len(shape):
            return (Ellipsis,)
        rows = max(1, _REFRACTION_BLOCK_PIXELS // max(1, int(np.prod(shape[1:], dtype=np.int64))))
        return (slice(start, start + rows) for start in range(0, shape[0], rows))

    def eq_q_oop(x, y, z, wavelength=None, incident_angle=0.0, tilt_angle=0.0, sample_orientation=1):
        out = np.array(evaluate(stock("qoop_nm^-1", incident_angle, tilt_angle, sample_orientation),
                                x, y, z, wavelength), dtype=np.float64)
        for part in blocks(out.shape):
            out[part] += shift_of(out[part], wavelength, incident_angle, tilt_angle)
        return out

    def from_parts(base_name, combine, x, y, z, wavelength, incident_angle, tilt_angle, sample_orientation):
        out = np.array(evaluate(stock(base_name, incident_angle, tilt_angle, sample_orientation),
                                x, y, z, wavelength), dtype=np.float64)
        q_oop = stock("qoop_nm^-1", incident_angle, tilt_angle, sample_orientation)
        q_ip = stock("qip_nm^-1", incident_angle, tilt_angle, sample_orientation)
        for part in blocks(out.shape):
            xs, ys, zs = (np.asarray(v)[part] for v in (x, y, z))
            oop = np.asarray(evaluate(q_oop, xs, ys, zs, wavelength), dtype=np.float64)
            ip = np.asarray(evaluate(q_ip, xs, ys, zs, wavelength), dtype=np.float64)
            out[part] += combine(ip, oop + shift_of(oop, wavelength, incident_angle, tilt_angle)) - combine(ip, oop)
        return out

    def eq_q_total(x, y, z, wavelength=None, incident_angle=0.0, tilt_angle=0.0, sample_orientation=1):
        return from_parts("qtot_nm^-1", np.hypot, x, y, z, wavelength, incident_angle, tilt_angle, sample_orientation)

    def eq_chi_gi(x, y, z, wavelength=None, incident_angle=0.0, tilt_angle=0.0, sample_orientation=1):
        return from_parts("chigi_rad", np.arctan2, x, y, z, wavelength, incident_angle, tilt_angle,
                          sample_orientation)

    common = {"incident_angle": 0.0, "tilt_angle": 0.0, "sample_orientation": 1, "positive": False}
    chi_suffix = "deg" if polar_degrees else "rad"
    units = RefractedUnits(
        UnitFiber(f"qoop_{tag}_{suffix}", scale=q_scale, label=f"Refracted q_oop ({suffix})", equation=eq_q_oop,
                  short_name="qoop", unit_symbol=suffix, **common),
        UnitFiber(f"qtot_{tag}_{suffix}", scale=q_scale, label=f"Refracted |q| ({suffix})", equation=eq_q_total,
                  short_name="qtot", unit_symbol=suffix, **common),
        UnitFiber(f"chigi_{tag}_{chi_suffix}", scale=180.0 / np.pi if polar_degrees else 1.0,
                  label=f"Refracted polar angle chi ({chi_suffix})", equation=eq_chi_gi, short_name="chigi",
                  unit_symbol="degree" if polar_degrees else "rad", period=360.0 if polar_degrees else 2.0 * np.pi,
                  **common),
    )
    for unit in units:
        unit.locks_numexpr = True  # the project fiber integrator then leaves its shift outside the lock
    return units


def _posed(unit: Any, incident_angle: float, tilt_angle: float, sample_orientation: int) -> Any:
    unit.incident_angle, unit.tilt_angle, unit.sample_orientation = (
        float(incident_angle), float(tilt_angle), int(sample_orientation))
    return unit


def _to_result_2d(result: Any, unit_fallback: str,
                  azim_unit_fallback: str = "qoop_A^-1") -> IntegrationResult2D:
    """Convert pyFAI grazing-incidence 2D result → ``IntegrationResult2D``.

    Handles both pyFAI versions:
      * pyFAI 2025.x: ``integrate2d_grazing_incidence`` returns a plain
        ``Integrate2dResult`` whose ``.radial`` axis (length ``npt_ip``)
        is the in-plane axis and ``.azimuthal`` (length ``npt_oop``) is
        the out-of-plane axis.
      * pyFAI 2026.x+: returns ``Integrate2dFiberResult`` with explicit
        ``.inplane`` / ``.outofplane`` attributes — the renamed aliases
        for the same two axes.
    """
    # pyFAI shape: (npt_oop, npt_ip) → transpose to (npt_ip, npt_oop).
    # NaN-mask empty bins BEFORE the transpose, while intensity/sigma are still
    # in pyFAI orientation (matching result.count) — see _nan_empty_2d.
    intensity = _nan_empty_2d(result.intensity, result).T
    sigma = (
        _nan_empty_2d(result.sigma, result).T
        if result.sigma is not None
        else None
    )
    inplane = getattr(result, "inplane", None)
    if inplane is None:
        inplane = result.radial
    outofplane = getattr(result, "outofplane", None)
    if outofplane is None:
        outofplane = result.azimuthal
    ip_unit = getattr(result, "ip_unit", None)
    oop_unit = getattr(result, "oop_unit", None)
    return IntegrationResult2D(
        radial=np.asarray(inplane, dtype=float),
        azimuthal=np.asarray(outofplane, dtype=float),
        intensity=intensity,
        sigma=sigma,
        unit=str(ip_unit) if ip_unit is not None else unit_fallback,
        # pyFAI 2025.x results carry no ip/oop unit attrs, so the fallback
        # must match the TRANSFORM: hardcoding qoop here labeled the polar
        # chi axis "Q_oop (A^-1)" in the GUI (wrong unit AND wrong name).
        azimuthal_unit=(str(oop_unit) if oop_unit is not None
                        else azim_unit_fallback),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def create_fiber_integrator(
    poni: PONI,
    incident_angle: float,
    tilt_angle: float = 0.0,
    sample_orientation: int = 1,
    angle_unit: str = "deg",
) -> FiberIntegrator:
    """
    Create a ``FiberIntegrator`` from a project ``PONI`` dataclass.

    Parameters
    ----------
    poni : PONI
        Calibration geometry.
    incident_angle : float
        Grazing-incidence angle of the X-ray beam relative to the sample surface.
    tilt_angle : float, optional
        In-plane tilt of the sample.
    sample_orientation : int, optional
        EXIF-style sample orientation flag (1–8).  Default 1 = detector
        horizontal, beam from left.
    angle_unit : {'deg', 'rad'}, optional
        Unit for ``incident_angle`` and ``tilt_angle``.  Default ``"deg"``.

    Returns
    -------
    FiberIntegrator
        Configured pyFAI grazing-incidence integrator.

    Raises
    ------
    ImportError
        If ``FiberIntegrator`` is unavailable (pyFAI < 2025.01).
    """
    fi = _fiber_from_integrator(
        poni_to_integrator(poni),
        incident_angle=incident_angle,
        tilt_angle=tilt_angle,
        sample_orientation=sample_orientation,
        angle_unit=angle_unit,
    )

    logger.debug(
        "FiberIntegrator created: incident=%.4f rad tilt=%.4f rad orientation=%d",
        getattr(fi, _ATTR_INC), getattr(fi, _ATTR_TILT), sample_orientation,
    )
    return fi


def _nan_empty_1d(result, arr=None):
    """Return a 1D result's intensity (or ``arr``) with EMPTY bins set to NaN.

    pyFAI fills bins with no contributing pixels (``count == 0``) with 0, so a
    frozen output range wider than the data (the GI-freeze coverage pad) — and
    any fully-masked gap — would plot/aggregate as a spurious flat 0/dummy line
    (the points-at-negative-Q artifact).  NaN-marking those bins keeps them out
    of the plot; the aggregations are NaN-aware (nanmean/nansum) and the
    equivalence spine compares with equal_nan.  Defensive: if no per-bin
    ``count`` is exposed (some fiber methods), the array is returned
    unchanged.
    """
    intensity = np.asarray(result.intensity if arr is None else arr, dtype=float)
    count = getattr(result, "count", None)
    if count is not None:
        count = np.asarray(count)
        if count.shape == intensity.shape:
            intensity = np.where(count == 0, np.nan, intensity)
    return intensity


def _nan_empty_2d(arr, result):
    """2D analog of :func:`_nan_empty_1d`: return ``arr`` with EMPTY bins
    (``result.count == 0``) set to NaN.

    The GI 2D cake never got the 1D path's empty-bin treatment, so the missing
    wedge / masked detector gaps — which pyFAI fills with the dummy (``-1`` under
    the Python histogram method; ``0`` under split methods) — averaged into the
    cake→1D projection (``nanmean`` treats ``-1`` as real data) and the 2D Overall
    aggregate, dragging the projected profile spuriously negative/depressed across
    the gap columns.  Keyed on COUNT, not value, so genuine zero-photon bins
    (``count > 0``, intensity ``0``) are PRESERVED and the split-method ``0``/dummy
    fills are caught too.  ``arr`` must be in pyFAI orientation (same shape as
    ``result.count``) — call this BEFORE the ``(npt_oop, npt_ip)→(npt_ip, npt_oop)``
    transpose.  Defensive: unchanged if no shape-matching per-bin count is exposed.
    """
    arr = np.asarray(arr, dtype=float)
    count = getattr(result, "count", None)
    if count is not None:
        count = np.asarray(count)
        if count.shape == arr.shape:
            arr = np.where(count == 0, np.nan, arr)
    return arr


def exact_window_mask(fi, shape, windows, incident_angle, tilt_angle, sample_orientation, mask):
    """``mask`` with every pixel outside the explicit GI ranges masked: a pixel counts only when each
    coordinate with a range lies inside it, bounds included (Stitch's GI cuts, ``multi._gi_window_mask``).

    pyFAI's histogram admits pixels up to one bin below an explicit range and a hair above it (it
    truncates a fractional bin index in (-1, 0) to bin 0 and stretches the top edge). ``windows`` are
    (fiber unit, range or None) pairs; angles are in radians, as the integration's. The coordinates are
    computed after ``reset_integrator`` for these angles, which pyFAI's own call then keeps (its
    center-array cache is keyed by the unit alone). No explicit range: ``mask`` unchanged.
    """
    windows = tuple((name, bounds) for name, bounds in windows if bounds is not None)
    if not windows:
        return mask
    from pyFAI.units import get_unit_fiber
    outside = np.zeros(shape, dtype=bool)
    for name, (low, high) in windows:
        # a unit object (a refracted unit) is posed as given; a name is pyFAI's registered unit
        unit = (get_unit_fiber(str(name), incident_angle=incident_angle, tilt_angle=tilt_angle,
                               sample_orientation=sample_orientation, angle_unit="rad") if isinstance(name, str)
                else _posed(name, incident_angle, tilt_angle, sample_orientation))
        fi.reset_integrator(unit.incident_angle, unit.tilt_angle, unit.sample_orientation)
        values = np.asarray(fi.array_from_unit(shape, "center", unit, scale=True))
        outside |= ~((values >= low) & (values <= high))
    return outside if mask is None else np.logical_or(mask, outside)


def integrate_gi_1d(
    image: np.ndarray,
    fi: FiberIntegrator,
    npt: int = 1000,
    npt_oop: int | None = None,
    unit: str = "qoop_A^-1",
    method: str = "cython",
    mask: np.ndarray | None = None,
    radial_range: tuple[float, float] | None = None,
    azimuth_range: tuple[float, float] | None = None,
    incident_angle: float | None = None,
    tilt_angle: float | None = None,
    sample_orientation: int | None = None,
    vertical_integration: bool = True,
    refraction: tuple[float, float] | None = None,
    **kwargs: Any,
) -> IntegrationResult1D:
    """
    1-D grazing-incidence integration via
    ``FiberIntegrator.integrate1d_grazing_incidence``.

    Parameters
    ----------
    image : ndarray
        2-D detector image.
    fi : FiberIntegrator
        Configured fiber integrator from :func:`create_fiber_integrator`.
    npt : int, optional
        Number of output bins for the in-plane axis (``npt_ip``).
    npt_oop : int or None, optional
        Number of output bins for the out-of-plane axis.  If *None*,
        defaults to ``npt`` (same resolution for both axes).
    unit : str, optional
        Out-of-plane (OOP) coordinate unit, e.g. ``"qoop_A^-1"``.
        Override in-plane unit via ``unit_ip=`` in ``**kwargs``.
    method : str, optional
        Integration method.  Default ``"cython"`` (compiled histogram).
    mask : ndarray or None, optional
        Boolean bad-pixel mask.
    radial_range : tuple of float or None, optional
        In-plane range ``(min, max)`` → ``ip_range``.
    azimuth_range : tuple of float or None, optional
        Out-of-plane range ``(min, max)`` → ``oop_range``.
    incident_angle, tilt_angle : float or None, optional
        Override geometry for this call (degrees).  Cached for future calls.
    sample_orientation : int or None, optional
        Override sample orientation for this call.
    vertical_integration : bool, optional
        If *True* (default), integrate over IP and return a 1-D OOP profile
        (Q_oop).  If *False*, integrate over OOP and return a 1-D IP profile
        (Q_ip).
    **kwargs
        Forwarded to ``fi.integrate1d_grazing_incidence``.

    Returns
    -------
    IntegrationResult1D
    """
    inc, tilt, orient = _effective_gi_params(fi, incident_angle, tilt_angle, sample_orientation)
    unit_ip = kwargs.pop("unit_ip", _DEFAULT_UNIT_IP)
    _npt_oop = npt_oop if npt_oop is not None else npt
    label = None
    if refraction is not None and vertical_integration:
        # GI-CORRECTIONS-1222: the q_oop profile on the film's refracted q_oop' (the window in q_ip is unchanged)
        label = str(unit)
        unit = refracted_fiber_units(*refraction, radial_unit="A^-1" if "A^-1" in label else "nm^-1").q_oop

    mask = mask_with_detector(fi, mask)   # geometric gaps: always-on
    # exactly the explicit window, as Stitch's GI cuts (deferred item 8, GI-WIN)
    mask = exact_window_mask(fi, np.shape(image), ((unit_ip, radial_range), (unit, azimuth_range)),
                             inc, tilt, orient, mask)
    result = fi.integrate1d_grazing_incidence(
        image,
        npt_ip=npt,
        npt_oop=_npt_oop,
        unit_ip=unit_ip,
        unit_oop=unit,
        sample_orientation=orient,
        method=method,
        mask=mask,
        ip_range=radial_range,
        oop_range=azimuth_range,
        incident_angle=inc,
        tilt_angle=tilt,
        vertical_integration=vertical_integration,
        **kwargs,
    )
    sigma = result.sigma if result.sigma is not None else None
    radial = getattr(result, "integrated", None)
    if radial is None:
        radial = result.radial
    return IntegrationResult1D(
        radial=np.asarray(radial, dtype=float),
        intensity=_nan_empty_1d(result),
        sigma=np.asarray(sigma, dtype=float) if sigma is not None else None,
        unit=_unit_str(result.unit) if label is None else label,
    )


def integrate_gi_2d(
    image: np.ndarray,
    fi: FiberIntegrator,
    npt_rad: int = 500,
    npt_azim: int = 500,
    unit: str = "qip_A^-1",
    method: str = "cython",
    mask: np.ndarray | None = None,
    radial_range: tuple[float, float] | None = None,
    azimuth_range: tuple[float, float] | None = None,
    incident_angle: float | None = None,
    tilt_angle: float | None = None,
    sample_orientation: int | None = None,
    refraction: tuple[float, float] | None = None,
    **kwargs: Any,
) -> IntegrationResult2D:
    """
    2-D grazing-incidence map ``(Q_ip, Q_oop)`` via
    ``FiberIntegrator.integrate2d_grazing_incidence``.

    Parameters
    ----------
    image : ndarray
        2-D detector image.
    fi : FiberIntegrator
        Configured fiber integrator.
    npt_rad : int, optional
        In-plane bins → radial axis of output.
    npt_azim : int, optional
        Out-of-plane bins → azimuthal axis of output.
    unit : str, optional
        In-plane unit, e.g. ``"qip_A^-1"``.
        Override OOP unit via ``unit_oop=`` in ``**kwargs``.
    method : str, optional
        Integration method.  Default ``"cython"`` (compiled histogram).
    mask : ndarray or None, optional
        Boolean bad-pixel mask.
    radial_range : tuple of float or None, optional
        In-plane range → ``ip_range``.
    azimuth_range : tuple of float or None, optional
        Out-of-plane range → ``oop_range``.
    incident_angle, tilt_angle : float or None, optional
        Override geometry for this call (degrees).
    sample_orientation : int or None, optional
        Override sample orientation.
    **kwargs
        Forwarded to ``fi.integrate2d_grazing_incidence``.

    Returns
    -------
    IntegrationResult2D
        ``radial`` = in-plane axis (npt_rad,),
        ``azimuthal`` = out-of-plane axis (npt_azim,),
        ``intensity.shape == (npt_rad, npt_azim)``.
    """
    inc, tilt, orient = _effective_gi_params(fi, incident_angle, tilt_angle, sample_orientation)
    unit_oop = kwargs.pop("unit_oop", _DEFAULT_UNIT_OOP)
    label = None
    if refraction is not None:
        # GI-CORRECTIONS-1222: the q_oop axis is the film's refracted q_oop' (q_ip is unchanged)
        label = str(unit_oop)
        unit_oop = refracted_fiber_units(*refraction, radial_unit="A^-1" if "A^-1" in label else "nm^-1").q_oop

    mask = mask_with_detector(fi, mask)   # geometric gaps: always-on
    result = fi.integrate2d_grazing_incidence(
        image,
        npt_ip=npt_rad,
        npt_oop=npt_azim,
        unit_ip=unit,
        unit_oop=unit_oop,
        sample_orientation=orient,
        method=method,
        mask=mask,
        ip_range=radial_range,
        oop_range=azimuth_range,
        incident_angle=inc,
        tilt_angle=tilt,
        **kwargs,
    )
    converted = _to_result_2d(result, unit_fallback=unit)
    if label is not None:
        converted.azimuthal_unit = label  # the measured axis's label: a digest never reaches a saved unit
    return converted


def integrate_gi_polar(
    image: np.ndarray,
    fi: FiberIntegrator,
    npt_rad: int = 500,
    npt_azim: int = 500,
    unit: str = "q_A^-1",
    method: str = "cython",
    mask: np.ndarray | None = None,
    radial_range: tuple[float, float] | None = None,
    azimuth_range: tuple[float, float] | None = None,
    incident_angle: float | None = None,
    tilt_angle: float | None = None,
    sample_orientation: int | None = None,
    refraction: tuple[float, float] | None = None,
    **kwargs: Any,
) -> IntegrationResult2D:
    """
    2-D polar map ``(Q_total, polar_angle χ)`` via
    ``FiberIntegrator.integrate2d_polar``.

    Units are fixed internally as ``qtot_A^-1`` (or ``qtot_nm^-1``) vs
    ``chigi_deg``.  The ``unit`` parameter controls only the Q-axis prefix.

    Parameters
    ----------
    image : ndarray
        2-D detector image.
    fi : FiberIntegrator
        Configured fiber integrator.
    npt_rad : int, optional
        Q-total bins → radial axis.
    npt_azim : int, optional
        Polar-angle bins → azimuthal axis.
    unit : str, optional
        Hint for Q unit: ``"q_A^-1"`` → ``qtot_A^-1``;
        anything else → ``qtot_nm^-1``.
    method : str, optional
        Integration method.  Default ``"cython"`` (compiled histogram).
    mask : ndarray or None, optional
        Boolean bad-pixel mask.
    incident_angle, tilt_angle : float or None, optional
        Override geometry (degrees).
    sample_orientation : int or None, optional
        Override sample orientation.
    **kwargs
        Forwarded to ``integrate2d_polar`` / ``integrate2d_fiber``.

    Returns
    -------
    IntegrationResult2D
        ``radial`` = Q_total axis, ``azimuthal`` = polar angle (chigi).
    """
    inc, tilt, orient = _effective_gi_params(fi, incident_angle, tilt_angle, sample_orientation)
    radial_unit = "A^-1" if "A^-1" in unit else "nm^-1"
    if azimuth_range is not None:
        # pyFAI wraps out-of-domain polar requests instead of clamping.
        azimuth_range = (max(float(azimuth_range[0]), -180.0),
                         min(float(azimuth_range[1]), 180.0))

    mask = mask_with_detector(fi, mask)   # geometric gaps: always-on
    if refraction is not None:
        # GI-CORRECTIONS-1222: the polar map on the film's refracted |q|' and chi_GI', as integrate2d_polar builds it
        units = refracted_fiber_units(*refraction, radial_unit=radial_unit)
        result = fi.integrate2d_fiber(
            image, npt_ip=npt_rad, unit_ip=units.q_total, ip_range=radial_range, npt_oop=npt_azim,
            unit_oop=units.chi_gi, oop_range=azimuth_range, sample_orientation=orient, method=method, mask=mask,
            incident_angle=inc, tilt_angle=tilt, **kwargs)
        converted = _to_result_2d(result, unit_fallback=f"qtot_{radial_unit}", azim_unit_fallback="chigi_deg")
        converted.unit, converted.azimuthal_unit = f"qtot_{radial_unit}", "chigi_deg"
        return converted
    result = fi.integrate2d_polar(
        polar_degrees=True,
        radial_unit=radial_unit,
        data=image,
        npt_ip=npt_rad,
        npt_oop=npt_azim,
        sample_orientation=orient,
        method=method,
        mask=mask,
        ip_range=radial_range,
        oop_range=azimuth_range,
        incident_angle=inc,
        tilt_angle=tilt,
        **kwargs,
    )
    return _to_result_2d(result, unit_fallback=f"qtot_{radial_unit}",
                         azim_unit_fallback="chigi_deg")


def integrate_gi_exitangles(
    image: np.ndarray,
    fi: FiberIntegrator,
    npt_rad: int = 500,
    npt_azim: int = 500,
    unit: str = "q_A^-1",
    method: str = "cython",
    mask: np.ndarray | None = None,
    radial_range: tuple[float, float] | None = None,
    azimuth_range: tuple[float, float] | None = None,
    incident_angle: float | None = None,
    tilt_angle: float | None = None,
    sample_orientation: int | None = None,
    gi_exit_angle_convention: str = "xdart_reflection_qoop_v1",
    **kwargs: Any,
) -> IntegrationResult2D:
    """
    2-D xdart physical exit-angle map ``(horizontal, vertical)``.  The vertical
    coordinate is reconstructed from q-oop and the exact integrator wavelength;
    pyFAI's version-specific exit-angle map is not used.

    The direct reciprocal-space map ``(Q_xy, Q_z)`` for GIWAXS.  Units are
    exit-angles in degrees by default; pass ``angle_degrees=False`` in
    ``**kwargs`` for radians.

    Parameters
    ----------
    image : ndarray
        2-D detector image.
    fi : FiberIntegrator
        Configured fiber integrator.
    npt_rad : int, optional
        Horizontal exit-angle bins → radial axis.
    npt_azim : int, optional
        Vertical exit-angle bins → azimuthal axis.
    unit : str, optional
        Kept for API consistency; unused (units are fixed as exit angles).
    method : str, optional
        Integration method.  Default ``"cython"`` (compiled histogram).
    mask : ndarray or None, optional
        Boolean bad-pixel mask.
    incident_angle, tilt_angle : float or None, optional
        Override geometry (degrees).
    sample_orientation : int or None, optional
        Override sample orientation.
    **kwargs
        Forwarded to ``integrate2d_exitangles`` / ``integrate2d_fiber``.
        Pass ``angle_degrees=False`` for radian output.

    Returns
    -------
    IntegrationResult2D
        ``radial`` = horizontal exit angle axis,
        ``azimuthal`` = vertical exit angle axis.
    """
    inc, tilt, orient = _effective_gi_params(fi, incident_angle, tilt_angle, sample_orientation)
    angle_degrees = kwargs.pop("angle_degrees", True)
    from xrd_tools.corrections.grazing import (  # noqa: PLC0415
        GI_EXIT_ANGLE_CONVENTION,
        validate_gi_exit_angle_convention,
    )
    convention = validate_gi_exit_angle_convention(gi_exit_angle_convention)
    if convention != GI_EXIT_ANGLE_CONVENTION:
        raise ValueError("legacy GI exit-angle axes are preserved, not recomputed")
    unit_ip, unit_oop = _xdart_exit_angle_units(
        incident_angle=inc,
        tilt_angle=tilt,
        sample_orientation=orient,
        degrees=angle_degrees,
    )

    mask = mask_with_detector(fi, mask)   # geometric gaps: always-on
    result = fi.integrate2d_fiber(
        data=image,
        npt_ip=npt_rad,
        npt_oop=npt_azim,
        unit_ip=unit_ip,
        unit_oop=unit_oop,
        sample_orientation=orient,
        method=method,
        mask=mask,
        ip_range=radial_range,
        oop_range=azimuth_range,
        incident_angle=inc,
        tilt_angle=tilt,
        **kwargs,
    )
    return _to_result_2d(result, unit_fallback="exit_angle_horz_deg",
                         azim_unit_fallback="exit_angle_vert_deg")


def gi_total_q_uses_radial(azimuth_range) -> bool:
    """Whether the total-q profile uses pyFAI's radial integration (full χ).

    Only that path propagates an error model or explicit variance into sigma;
    a χ wedge goes through ``integrate1d_polar``, which returns none.
    """
    return azimuth_range is None


def integrate_gi_polar_1d(
    image: np.ndarray,
    fi: FiberIntegrator,
    npt: int = 1000,
    unit: str = "q_A^-1",
    method: str = "cython",
    mask: np.ndarray | None = None,
    radial_range: tuple[float, float] | None = None,
    azimuth_range: tuple[float, float] | None = None,
    incident_angle: float | None = None,
    tilt_angle: float | None = None,
    sample_orientation: int | None = None,
    refraction: tuple[float, float] | None = None,
    **kwargs: Any,
) -> IntegrationResult1D:
    """
    1-D polar-coordinate integration: intensity vs Q_total (chi-integrated).

    Fast path
    ---------
    When ``azimuth_range is None`` (the common "integrate over all χ" case),
    this is numerically identical to a standard ``AzimuthalIntegrator.integrate1d``
    on the q magnitude — every detector pixel ends up in the same q bin either
    way, because q is invariant under sample rotation.  Since
    ``FiberIntegrator`` IS an ``AzimuthalIntegrator``, we call its inherited
    ``integrate1d`` directly: a single-pass 1-D rebin, much faster than the
    2D-rebin-then-collapse path of ``integrate1d_polar``.

    When ``azimuth_range`` is set (partial-χ wedge), we fall back to
    ``FiberIntegrator.integrate1d_polar`` so the χ filter is applied
    on the intermediate 2-D ``(q_ip, q_oop)`` grid where the polar mask
    is well-defined.

    Parameters
    ----------
    image : ndarray
        2-D detector image.
    fi : FiberIntegrator
        Configured fiber integrator from :func:`create_fiber_integrator`.
    npt : int, optional
        Number of output radial bins.  In the slow path, also used as both
        ``npt_ip`` and ``npt_oop`` for the intermediate 2-D polar map.
    unit : str, optional
        Hint for the Q axis unit: ``"q_A^-1"`` (or any string containing
        ``"A^-1"``) → ``"A^-1"``; anything else → ``"nm^-1"``.
    method : str, optional
        Integration method.  Default ``"cython"`` (compiled histogram).
    mask : ndarray or None, optional
        Boolean bad-pixel mask.
    incident_angle, tilt_angle : float or None, optional
        Override geometry for this call (degrees).  Cached for future calls.
    sample_orientation : int or None, optional
        Override sample orientation for this call.
    **kwargs
        Forwarded to the chosen integrator.  Useful options for the slow path
        include ``radial_integration`` (bool, default ``False``) and
        ``polar_degrees`` (bool, default ``True``).

    Returns
    -------
    IntegrationResult1D
        ``radial`` = Q_total axis, ``intensity`` = chi-integrated profile.
    """
    inc, tilt, orient = _effective_gi_params(fi, incident_angle, tilt_angle, sample_orientation)
    radial_unit = "A^-1" if "A^-1" in unit else "nm^-1"

    if refraction is not None:
        # GI-CORRECTIONS-1222: |q|' over chi_GI' through the fiber path, as integrate1d_polar builds it, in a chi
        # wedge or over all chi (the measured fast path's 2-theta q cannot be refracted); fiber integration returns
        # no sigma, so a refracted q_total has no uncertainty
        units = refracted_fiber_units(*refraction, radial_unit=radial_unit)
        full = gi_total_q_uses_radial(azimuth_range)
        fiber_kwargs = {k: v for k, v in kwargs.items() if k not in {"polar_degrees", "radial_integration"}}
        mask = mask_with_detector(fi, mask)   # geometric gaps: always-on
        result = fi.integrate_fiber(
            image, npt_ip=npt, unit_ip=units.q_total, ip_range=radial_range, npt_oop=npt, unit_oop=units.chi_gi,
            oop_range=(-180.0, 180.0) if full else azimuth_range, vertical_integration=False,
            sample_orientation=orient, method=method, mask=mask, incident_angle=inc, tilt_angle=tilt,
            **fiber_kwargs)
        radial = getattr(result, "integrated", None)
        return IntegrationResult1D(
            radial=np.asarray(result.radial if radial is None else radial, dtype=float),
            intensity=_nan_empty_1d(result),  # pyFAI's fiber path returns no sigma (test_gi_refraction R7)
            sigma=None if result.sigma is None else np.asarray(result.sigma, dtype=float),
            unit=f"q_{radial_unit}" if full else f"qtot_{radial_unit}")  # the measured path's label

    # --- fast path: full χ → standard 1D azimuthal integration --------------
    if gi_total_q_uses_radial(azimuth_range):
        # Strip kwargs only meaningful to fiber-specific methods so they
        # don't poison the standard integrate1d call.
        _fiber_only = {
            "polar_degrees", "radial_integration",
            "ip_range", "oop_range",
            "sample_orientation", "incident_angle", "tilt_angle",
            "npt_ip", "npt_oop", "vertical_integration", "unit_oop",
        }
        std_kwargs = {k: v for k, v in kwargs.items() if k not in _fiber_only}
        std_unit = f"q_{radial_unit}"
        mask = mask_with_detector(fi, mask)   # geometric gaps: always-on
        result = fi.integrate1d(
            data=image,
            npt=npt,
            unit=std_unit,
            method=method,
            mask=mask,
            radial_range=radial_range,
            **std_kwargs,
        )
        sigma = result.sigma if result.sigma is not None else None
        return IntegrationResult1D(
            radial=np.asarray(result.radial, dtype=float),
            intensity=_nan_empty_1d(result),
            sigma=np.asarray(sigma, dtype=float) if sigma is not None else None,
            unit=_unit_str(result.unit) if result.unit is not None else std_unit,
        )

    # --- slow path: restricted χ wedge → polar method -----------------------
    mask = mask_with_detector(fi, mask)   # geometric gaps: always-on
    result = fi.integrate1d_polar(
        polar_degrees=True,
        radial_unit=radial_unit,
        data=image,
        npt_ip=npt,
        npt_oop=npt,
        sample_orientation=orient,
        method=method,
        mask=mask,
        ip_range=radial_range,
        oop_range=azimuth_range,
        incident_angle=inc,
        tilt_angle=tilt,
        **kwargs,
    )
    sigma = result.sigma if result.sigma is not None else None
    # Use .integrated (not .radial) for fiber/GI results to avoid pyFAI warning
    radial = getattr(result, "integrated", None)
    if radial is None:
        radial = result.radial
    return IntegrationResult1D(
        radial=np.asarray(radial, dtype=float),
        intensity=_nan_empty_1d(result),
        sigma=np.asarray(sigma, dtype=float) if sigma is not None else None,
        unit=_unit_str(result.unit),
    )


def integrate_gi_azimuthal_1d(
    image: np.ndarray,
    fi: FiberIntegrator,
    npt: int = 500,
    npt_q: int = 1000,
    method: str = "cython",
    mask: np.ndarray | None = None,
    radial_range: tuple[float, float] | None = None,    # q_total band
    azimuth_range: tuple[float, float] | None = None,   # optional χ_GI clip
    incident_angle: float | None = None,
    tilt_angle: float | None = None,
    sample_orientation: int | None = None,
    refraction: tuple[float, float] | None = None,
    **kwargs: Any,
) -> IntegrationResult1D:
    """GI azimuthal profile: pooled **I vs χ_GI** (= arctan(q_oop/q_ip),
    ``chigi_deg``) over a q_total band.

    The GI analog of :func:`xrd_tools.integrate.single.integrate_radial`.  Uses
    ``FiberIntegrator.integrate1d_polar(radial_integration=True)`` -- the flag that
    flips the polar output from I(q_total) to I(χ_GI).  Note the parameter
    inversion (``unit_ip``=q_total, ``unit_oop``=χ_GI): the **output χ bins** =
    ``npt_oop``, the **q sampling** = ``npt_ip``, the **q band** = ``ip_range``, and
    an optional χ clip = ``oop_range``.  Empty (``count == 0``) χ bins -> NaN (the
    missing wedge leaves real gaps; keep genuine zeros).  No fast path -- the
    azimuthal output always needs the 2D-rebin-then-pool polar path.

    Parameters
    ----------
    npt : int
        χ_GI output bins (the azimuthal axis, ``chigi_deg``).
    npt_q : int
        q_total sampling across the integrated band.
    radial_range : (float, float) or None
        ``(qmin, qmax)`` q_total band to integrate over (Å⁻¹).
    azimuth_range : (float, float) or None
        Optional χ_GI clip (degrees).
    """
    inc, tilt, orient = _effective_gi_params(
        fi, incident_angle, tilt_angle, sample_orientation)
    if azimuth_range is None:
        # Match the GUI/rendered chi_GI convention for Auto.  Leaving this as
        # None lets pyFAI choose a geometry-derived extent that does not
        # reproduce an explicit full-range (-180..180) reduction.
        azimuth_range = (-180.0, 180.0)
    else:
        # pyFAI wraps out-of-domain polar requests instead of clamping.
        azimuth_range = (max(float(azimuth_range[0]), -180.0),
                         min(float(azimuth_range[1]), 180.0))
    mask = mask_with_detector(fi, mask)   # geometric gaps: always-on
    if refraction is not None:
        # GI-CORRECTIONS-1222: chi_GI' over a band of |q|', as integrate1d_polar(radial_integration=True) builds it
        units = refracted_fiber_units(*refraction, radial_unit="A^-1")
        result = fi.integrate_fiber(
            image, npt_oop=npt, unit_oop=units.chi_gi, npt_ip=npt_q, unit_ip=units.q_total, ip_range=radial_range,
            oop_range=azimuth_range, vertical_integration=True, sample_orientation=orient, incident_angle=inc,
            tilt_angle=tilt, method=method, mask=mask,
            **{k: v for k, v in kwargs.items() if k not in {"polar_degrees", "radial_integration"}})
        chi = getattr(result, "integrated", None)
        return IntegrationResult1D(
            radial=np.asarray(result.radial if chi is None else chi, dtype=float), intensity=_nan_empty_1d(result),
            sigma=None if result.sigma is None else np.asarray(result.sigma, dtype=float), unit="chigi_deg")
    result = fi.integrate1d_polar(
        data=image,
        radial_integration=True,        # -> I vs χ_GI (not I vs q_total)
        polar_degrees=True,             # ±180° χ_GI axis
        radial_unit="A^-1",
        npt_oop=npt,                    # χ_GI output bins
        npt_ip=npt_q,                   # q_total sampling
        ip_range=radial_range,          # q_total band integrated over
        oop_range=azimuth_range,        # optional χ_GI clip
        sample_orientation=orient,
        incident_angle=inc,
        tilt_angle=tilt,
        method=method,
        mask=mask,
        **kwargs,
    )
    sigma = result.sigma if result.sigma is not None else None
    # Use .integrated (not .radial) for fiber results to avoid the pyFAI warning.
    chi = getattr(result, "integrated", None)
    if chi is None:
        chi = result.radial
    return IntegrationResult1D(
        radial=np.asarray(chi, dtype=float),
        intensity=_nan_empty_1d(result),   # count==0 -> NaN (the missing wedge)
        sigma=np.asarray(sigma, dtype=float) if sigma is not None else None,
        unit="chigi_deg",
    )


def integrate_gi_exitangles_1d(
    image: np.ndarray,
    fi: FiberIntegrator,
    npt: int = 1000,
    method: str = "cython",
    mask: np.ndarray | None = None,
    radial_range: tuple[float, float] | None = None,
    azimuth_range: tuple[float, float] | None = None,
    incident_angle: float | None = None,
    tilt_angle: float | None = None,
    sample_orientation: int | None = None,
    gi_exit_angle_convention: str = "xdart_reflection_qoop_v1",
    **kwargs: Any,
) -> IntegrationResult1D:
    """
    1-D exit-angle integration: intensity vs physical vertical exit angle
    (horizontally integrated).

    Integrates xdart's physical exit-angle space.  The vertical output is the
    q-oop-derived reflected ``alpha_f`` axis.

    Parameters
    ----------
    image : ndarray
        2-D detector image.
    fi : FiberIntegrator
        Configured fiber integrator from :func:`create_fiber_integrator`.
    npt : int, optional
        Number of output bins.  Passed as both ``npt_ip`` and ``npt_oop``.
    method : str, optional
        Integration method.  Default ``"cython"`` (compiled histogram).
    mask : ndarray or None, optional
        Boolean bad-pixel mask.
    incident_angle, tilt_angle : float or None, optional
        Override geometry for this call (degrees).  Cached for future calls.
    sample_orientation : int or None, optional
        Override sample orientation for this call.
    **kwargs
        Forwarded to ``fi.integrate_fiber``.  Pass
        ``angle_degrees=False`` to get radian output, or
        ``vertical_integration=False`` to return the horizontal axis instead.

    Returns
    -------
    IntegrationResult1D
        ``radial`` = physical vertical exit-angle axis (degrees by default),
        ``intensity`` = horizontally integrated profile.
    """
    inc, tilt, orient = _effective_gi_params(fi, incident_angle, tilt_angle, sample_orientation)
    angle_degrees = kwargs.pop("angle_degrees", True)
    from xrd_tools.corrections.grazing import (  # noqa: PLC0415
        GI_EXIT_ANGLE_CONVENTION,
        validate_gi_exit_angle_convention,
    )
    convention = validate_gi_exit_angle_convention(gi_exit_angle_convention)
    if convention != GI_EXIT_ANGLE_CONVENTION:
        raise ValueError("legacy GI exit-angle axes are preserved, not recomputed")
    unit_ip, unit_oop = _xdart_exit_angle_units(
        incident_angle=inc,
        tilt_angle=tilt,
        sample_orientation=orient,
        degrees=angle_degrees,
    )

    mask = mask_with_detector(fi, mask)
    result = fi.integrate_fiber(
        data=image,
        npt_ip=npt,
        npt_oop=npt,
        unit_ip=unit_ip,
        unit_oop=unit_oop,
        sample_orientation=orient,
        method=method,
        mask=mask,
        incident_angle=inc,
        tilt_angle=tilt,
        ip_range=radial_range,
        oop_range=azimuth_range,
        **kwargs,
    )
    sigma = result.sigma if result.sigma is not None else None
    # Use .integrated (not .radial) for fiber/GI results to avoid pyFAI warning
    radial = getattr(result, "integrated", None)
    if radial is None:
        radial = result.radial
    return IntegrationResult1D(
        radial=np.asarray(radial, dtype=float),
        intensity=_nan_empty_1d(result),
        sigma=np.asarray(sigma, dtype=float) if sigma is not None else None,
        unit=_unit_str(result.unit),
    )


# ---------------------------------------------------------------------------
# Common-grid freeze (pure axis math)
# ---------------------------------------------------------------------------
#
# A grazing-incidence angle-dependence scan integrates many frames that must
# share ONE output grid (the stacked NeXus writer rejects per-frame axis drift).
# The GUI "freezes" a common output range from a few scout integrations and
# hands the same explicit range to every frame.  The *pure* part — given one or
# more scout results, compute the padded, unioned output range and which
# integration arg key it maps to — lives here so it is headless + testable and
# reusable by future RSM / stitching axis logic.  The GUI keeps only the Qt
# orchestration (pick + run the scout integrations, write the result into args).


def gi_1d_output_axis_key(gi_mode_1d: str | None) -> str:
    """Which 1D integration range arg controls the *output* axis for a GI mode.

    gid maps ``radial_range`` → in-plane (ip) and ``azimuth_range`` → out-of-plane
    (oop) output, so:

      * ``q_total`` / ``q_ip`` → in-plane output  → ``radial_range``
      * ``q_oop`` / ``exit_angle`` / ``chi_gi`` → out-of-plane output → ``azimuth_range``

    ``chi_gi`` (the azimuthal profile, I vs χ_GI) takes its output χ_GI axis from
    the oop/azimuth grid (``integrate1d_polar(radial_integration=True)`` with the χ
    bins on ``npt_oop`` / ``oop_range``), so it freezes on ``azimuth_range`` too.

    Freezing the wrong key leaves the real output axis auto-ranging per incidence
    angle, so it drifts across an angle scan → a non-uniform stack the writer
    rejects.  The 1D output axis is always stored in ``IntegrationResult1D.radial``
    regardless of mode.
    """
    return ('azimuth_range'
            if gi_mode_1d in ('q_oop', 'exit_angle', 'chi_gi')
            else 'radial_range')


def _padded_union_range(axes, pad_fraction: float = 0.02):
    """Padded union of the finite extents of several axis arrays.

    Returns ``(lo - pad, hi + pad)`` where ``lo`` is the min over all axes' finite
    minima and ``hi`` the max over their finite maxima (so the range brackets
    EVERY scout, not just one), with ``pad = max(span * pad_fraction, 1e-9)``.

    Returns ``None`` when no axis has finite samples, or the union is *collapsed*
    (span <= 0 — e.g. every scout degenerate at a 0° incidence): freezing a
    padded tiny range from a collapsed axis would clamp the whole scan onto it
    and blank the output, so the caller leaves the range unfrozen and surfaces
    the problem instead.
    """
    los, his = [], []
    for axis in axes:
        if axis is None:
            continue
        arr = np.asarray(axis, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            continue
        los.append(float(arr.min()))
        his.append(float(arr.max()))
    if not los:
        return None
    lo, hi = min(los), max(his)
    span = hi - lo
    if span <= 0:
        return None
    pad = max(span * pad_fraction, 1e-9)
    return lo - pad, hi + pad


def freeze_common_axis(results, *, gi_mode_1d: str | None = None,
                       pad_fraction: float = 0.02):
    """Compute the frozen 1D output-axis range from one or more scout results.

    Parameters
    ----------
    results
        A single :class:`IntegrationResult1D` or an iterable of them — the scout
        integrations (e.g. the lowest- and highest-incidence frames) whose output
        extents should be bracketed.
    gi_mode_1d
        The GI 1D mode; selects the output arg key (see
        :func:`gi_1d_output_axis_key`).
    pad_fraction
        Small fractional margin on the unioned span (default 2%).  It is
        load-bearing for COVERAGE: a fresh per-frame integration can land a few
        bins beyond the scout's auto-range extent (binning discretization), and
        without the margin the frozen range would CLIP that real data (see
        tests/.../test_gi_freeze_covers_last_frame_extent).  The margin makes
        empty bins beyond the real data; those should be filled with NaN (not a
        spurious dummy) so they are not plotted — see the q_total floor below,
        angular clamp below, and the NaN-empty follow-up.  For ``q_total`` the
        low margin is clamped to 0 (a magnitude can't be negative).

    Returns
    -------
    (key, range)
        ``key`` is the integration arg name (``'radial_range'`` or
        ``'azimuth_range'``); ``range`` is the padded union ``(lo, hi)`` covering
        every scout, or ``None`` if no scout yields a finite, non-collapsed
        extent (caller should then leave the range unfrozen).
    """
    if isinstance(results, IntegrationResult1D):
        results = [results]
    key = gi_1d_output_axis_key(gi_mode_1d)
    rng = _padded_union_range(
        [getattr(r, 'radial', None) for r in results], pad_fraction)
    # q_total is a MAGNITUDE (>= 0).  The symmetric pad_fraction must not push
    # its lower bound below 0 — a negative frozen radial_range makes pyFAI bin
    # empty q < 0 cells that integrate to a spurious flat dummy line at low Q
    # (visible as points at negative Q in the 1D plot).  q_ip (signed in-plane)
    # and q_oop (this codebase allows a signed out-of-plane scout) are left
    # alone; ``None`` defaults to q_total.  Mirrors _clamp_angle in
    # freeze_common_axes_2d (which keeps angular ranges within [-180, 180]).
    if rng is not None and gi_mode_1d in (None, 'q_total'):
        rng = (max(0.0, float(rng[0])), float(rng[1]))
    if rng is not None and gi_mode_1d in ('exit_angle', 'chi_gi'):
        rng = (max(float(rng[0]), -180.0), min(float(rng[1]), 180.0))
    return key, rng


def freeze_common_axes_2d(results, *, gi_mode_2d: str = 'qip_qoop',
                          pad_fraction: float = 0.02) -> dict:
    """Compute the frozen 2D ranges from one or more scout results.

    Returns a ``{arg_key: (lo, hi)}`` dict for the GI 2D range keys — ``x_range``/
    ``y_range`` for ``qip_qoop``, else ``radial_range``/``azimuth_range`` — each
    the padded union (covering every scout) of that axis' extents
    (``.radial`` → x/radial, ``.azimuthal`` → y/azimuth).  A key whose union is
    missing or collapsed is omitted, so the caller leaves it unfrozen.
    """
    if isinstance(results, IntegrationResult2D):
        results = [results]
    results = list(results)
    x_key, y_key = (('x_range', 'y_range') if gi_mode_2d == 'qip_qoop'
                    else ('radial_range', 'azimuth_range'))
    out: dict = {}
    rx = _padded_union_range(
        [getattr(r, 'radial', None) for r in results], pad_fraction)
    ry = _padded_union_range(
        [getattr(r, 'azimuthal', None) for r in results], pad_fraction)
    def _clamp_angle(rng):
        # pyFAI's polar/exit-angle domain is [-180, 180); a padded scout
        # range that overflows it (e.g. -183..186 from a full-wedge scout)
        # gets WRAPPED by pyFAI (-183 -> +177), collapsing the request to a
        # sliver and producing an all-dummy cake.
        if rng is None:
            return None
        return (max(float(rng[0]), -180.0), min(float(rng[1]), 180.0))

    angle_x = gi_mode_2d == 'exit_angles'
    angle_y = gi_mode_2d in ('q_chi', 'exit_angles')
    if rx is not None:
        out[x_key] = _clamp_angle(rx) if angle_x else rx
    if ry is not None:
        out[y_key] = _clamp_angle(ry) if angle_y else ry
    return out


__all__ = [
    "create_fiber_integrator",
    "integrate_gi_1d",
    "integrate_gi_2d",
    "integrate_gi_azimuthal_1d",
    "integrate_gi_exitangles",
    "integrate_gi_exitangles_1d",
    "integrate_gi_polar",
    "integrate_gi_polar_1d",
    "gi_1d_output_axis_key",
    "freeze_common_axis",
    "freeze_common_axes_2d",
]
