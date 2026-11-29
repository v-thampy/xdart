"""Histogram stitch backend — the shared per-pixel merge for ``pyfai_hist`` and
``xu_hist`` (design_stitching_jun2026.md §2.6).

A stitched pattern is ``I(q[,χ]) = Σ raw / Σ normalization`` over the pixels of
ALL frames falling in a (q[,χ]) bin — the SAME accumulator scheme as the per-frame
:class:`~xrd_tools.corrections.CorrectionStack` (P2a) and as RSM's gridder, only
the bin space differs.  Unlike pyFAI ``MultiGeometry`` this **streams** (one frame's
q-map + image resident at a time) and is engine-agnostic: it consumes a per-frame
**q-provider** yielding ``(|q|, χ, signal, normalization)``, so ``pyfai_hist`` (pyFAI
q/χ maps) and ``xu_hist`` (``Diffractometer.to_qconversion`` → ``Ang2Q.area``) share
one merge and differ only in the provider.  When q/χ ranges are omitted the merge
does a bounded-memory scout pass followed by the accumulation pass; explicit
ranges make it a single accumulation pass.

Intensity convention: the normalization is the per-pixel correction weight
(solid-angle · polarization · … from :class:`CorrectionStack`), i.e. the same
normalized solid-angle pyFAI ``integrate1d`` uses — so a single frame reproduces
``ai.integrate1d`` exactly.  (pyFAI ``MultiGeometry`` normalizes by the *absolute*
solid angle, so it agrees in shape up to a global scale.)
"""
from __future__ import annotations

import logging
from itertools import zip_longest
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from xrd_tools.core.containers import IntegrationResult1D, IntegrationResult2D
from xrd_tools.corrections.grazing import UNORIENT_DETECTOR_XY as _UNORIENT  # the one owner

logger = logging.getLogger(__name__)

#: a per-frame q-provider yields ``(q_A, chi_deg, signal, normalization)`` arrays.
QFrame = "tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]"


_MISSING = object()


def _finite_ranges(
    provider_frames: Iterable[Any],
    indices: tuple[int, ...],
) -> dict[int, tuple[float, float]]:
    ranges = {idx: [np.inf, -np.inf] for idx in indices}
    for f in provider_frames:
        for idx in indices:
            a = np.asarray(f[idx], dtype=float)
            m = np.isfinite(a)
            if m.any():
                ranges[idx][0] = min(ranges[idx][0], float(a[m].min()))
                ranges[idx][1] = max(ranges[idx][1], float(a[m].max()))
    out: dict[int, tuple[float, float]] = {}
    for idx, (lo, hi) in ranges.items():
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            raise ValueError("could not determine a finite q/chi range from the frames")
        out[idx] = (lo, hi)
    return out


def _replayable_frames(
    frames: Iterable[Any] | Callable[[], Iterable[Any]],
) -> Callable[[], Iterator[Any]]:
    """Return a callable frame iterator.

    Streaming callers pass a factory, so the optional scout and accumulation
    passes reread one image at a time.  Plain iterables are materialized for
    backward compatibility.
    """
    if callable(frames):
        return lambda: iter(frames())
    frame_list = list(frames)
    return lambda: iter(frame_list)


def stitch_q_grid(
    frames: Iterable[Any] | Callable[[], Iterable[Any]],
    *,
    mode: str = "1d",
    npt: int = 2000,
    npt_azim: int = 720,
    unit: str = "q_A^-1",
    radial_range: tuple[float, float] | None = None,
    azimuth_range: tuple[float, float] | None = None,
) -> IntegrationResult1D | IntegrationResult2D:
    """Merge a per-frame q-provider into a stitched 1D or 2D pattern.

    Parameters
    ----------
    frames : iterable or callable returning ``(q_A, chi_deg, signal, normalization)``
        One tuple per frame (e.g. from :func:`pyfai_q_frames`).  ``signal`` is the
        raw image; ``normalization`` the per-pixel correction weight (pixels with
        ``normalization <= 0`` or non-finite q are dropped — that is the mask).
        Passing a callable keeps memory bounded across the optional range scout;
        passing a plain iterable materializes it for replay compatibility.
    mode : {"1d", "2d"}
        1D → ``I(q)``; 2D → ``I(q, χ)``.
    npt, npt_azim : int
        Radial / azimuthal bin counts.
    radial_range, azimuth_range : (lo, hi), optional
        Explicit ranges.  ``None`` scouts them from the frames, which is still
        bounded in memory when ``frames`` is a callable but requires a second
        read/compute pass.

    Returns
    -------
    IntegrationResult1D | IntegrationResult2D
    """
    replay = _replayable_frames(frames)
    scout_indices: list[int] = []
    if radial_range is None:
        scout_indices.append(0)
    if mode == "2d" and azimuth_range is None:
        scout_indices.append(1)
    scouted = (
        _finite_ranges(replay(), tuple(scout_indices))
        if scout_indices else {}
    )

    qlo, qhi = radial_range if radial_range is not None else scouted[0]
    q_edges = np.linspace(qlo, qhi, npt + 1)
    q_centers = 0.5 * (q_edges[:-1] + q_edges[1:])

    if mode == "1d":
        sig = np.zeros(npt, dtype=float)
        nrm = np.zeros(npt, dtype=float)
        seen = 0
        for q, _chi, signal, norm in replay():
            seen += 1
            q = np.asarray(q, dtype=float).ravel()
            s = np.asarray(signal, dtype=float).ravel()
            w = np.asarray(norm, dtype=float).ravel()
            good = np.isfinite(q) & np.isfinite(s) & np.isfinite(w) & (w > 0)
            sig += np.histogram(q[good], q_edges, weights=s[good])[0]   # Σ raw
            nrm += np.histogram(q[good], q_edges, weights=w[good])[0]   # Σ norm
        if seen == 0:
            raise ValueError("stitch_q_grid: no frames")
        with np.errstate(divide="ignore", invalid="ignore"):
            intensity = sig / nrm                                       # Σraw / Σnorm
        intensity[nrm <= 0] = np.nan
        return IntegrationResult1D(radial=q_centers, intensity=intensity, unit=unit)

    if mode != "2d":
        raise ValueError(f"mode must be '1d' or '2d', got {mode!r}")

    clo, chi_hi = (azimuth_range if azimuth_range is not None else scouted[1])
    chi_edges = np.linspace(clo, chi_hi, npt_azim + 1)
    chi_centers = 0.5 * (chi_edges[:-1] + chi_edges[1:])
    sig2 = np.zeros((npt, npt_azim), dtype=float)
    nrm2 = np.zeros((npt, npt_azim), dtype=float)
    seen = 0
    for q, chi, signal, norm in replay():
        seen += 1
        q = np.asarray(q, dtype=float).ravel()
        chi = np.asarray(chi, dtype=float).ravel()
        s = np.asarray(signal, dtype=float).ravel()
        w = np.asarray(norm, dtype=float).ravel()
        good = (np.isfinite(q) & np.isfinite(chi) & np.isfinite(s)
                & np.isfinite(w) & (w > 0))
        sig2 += np.histogram2d(q[good], chi[good], [q_edges, chi_edges],
                               weights=s[good])[0]
        nrm2 += np.histogram2d(q[good], chi[good], [q_edges, chi_edges],
                               weights=w[good])[0]
    if seen == 0:
        raise ValueError("stitch_q_grid: no frames")
    with np.errstate(divide="ignore", invalid="ignore"):
        intensity2 = sig2 / nrm2
    intensity2[nrm2 <= 0] = np.nan
    return IntegrationResult2D(
        radial=q_centers, azimuthal=chi_centers, intensity=intensity2,
        unit=unit, azimuthal_unit="chi_deg")


def _normalization_array(normalization, *, who: str) -> np.ndarray | None:
    if normalization is None:
        return None
    mon = np.asarray(list(normalization), dtype=float)
    bad = ~np.isfinite(mon) | (mon <= 0)
    if bad.any():
        raise ValueError(
            "stitch monitor/normalization has invalid value(s) (non-finite "
            f"or <= 0) at frame index/indices {np.flatnonzero(bad).tolist()}: "
            f"{mon[bad].tolist()}")
    return mon


def _iter_image_integrator_pairs(images, integrators, normalization, *, who):
    """Stream image/integrator pairs and fail loud on a corrupting
    input — shared by the plain and GI q-providers.

    Catches the silent-corruption class: a frame/integrator length desync (``zip``
    would truncate, dropping whole frames) and a bad per-frame monitor (zero/NaN
    drops a frame; **negative** flips its sign and cancels healthy frames).
    """
    mon = _normalization_array(normalization, who=who)
    count = 0
    for count, (img, ai) in enumerate(
        zip_longest(images, integrators, fillvalue=_MISSING), start=1
    ):
        if img is _MISSING or ai is _MISSING:
            raise ValueError(
                f"{who}: image/integrator length mismatch — every frame needs "
                "exactly one integrator")
        if mon is not None and count > len(mon):
            raise ValueError(
                f"{who}: {len(mon)} monitor/normalization values for at least "
                f"{count} images")
        yield count - 1, ai, img, (None if mon is None else mon[count - 1])
    if mon is not None and len(mon) != count:
        raise ValueError(
            f"{who}: {len(mon)} monitor/normalization values for {count} images")


def pyfai_q_frames(
    images: Iterable[np.ndarray],
    integrators: Iterable[Any],
    *,
    corrections: Any = None,
    mask: np.ndarray | None = None,
    normalization: Iterable[float] | None = None,
) -> Iterator[Any]:
    """``pyfai_hist`` q-provider: per-frame ``(|q|_Å, χ_deg, signal, weight)`` from
    pyFAI ``AzimuthalIntegrator``s.

    ``|q|`` from ``ai.qArray()`` (nm⁻¹ → Å⁻¹), ``χ`` from ``ai.chiArray()``
    (deg); the per-pixel weight is ``corrections.normalization(ai)`` (an all-ones
    array when ``corrections`` is None).  A detector ``mask`` zeroes excluded
    pixels' weight; a per-frame monitor ``normalization`` scalar divides the
    signal (matching the MultiGeometry path).  Length validation is lazy because
    this is a streaming generator; callers that consume it through
    :func:`stitch_q_grid` or ``run_stitch`` drain it and enforce the checks.
    """
    for _i, ai, img, mon in _iter_image_integrator_pairs(
        images, integrators, normalization, who="pyfai_q_frames"
    ):
        shape = np.asarray(img).shape
        q = np.asarray(ai.qArray(shape=shape), dtype=float) / 10.0
        chi = np.degrees(np.asarray(ai.chiArray(shape=shape), dtype=float))
        if corrections is not None:
            w = np.asarray(corrections.normalization(ai, shape), dtype=float)
        else:
            w = np.ones(shape, dtype=float)
        if mask is not None:
            w = np.where(np.asarray(mask, dtype=bool), 0.0, w)
        signal = np.asarray(img, dtype=float)
        if mon is not None:
            signal = signal / mon
        yield q, chi, signal, w



#: How Stitch's refracted pixels are placed, as its provenance records it (GI-CORRECTIONS-1222, R1).
STITCH_REFRACTION_CONVENTION = (
    "transmitted-transmitted refraction as Int's (grazing.GI_REFRACTION_CONVENTION); the measured q vector moved "
    "along the sample normal by the change of its normal component; |q| and the detector chi from the moved vector "
    "with pyFAI's detector chi discontinuity (pyFAI's own values at delta = beta = 0); "
    "pixels above the horizon only, in the scout and the accumulation")


def refracted_stitch_q_chi(fi: Any, shape: tuple[int, int], q_oop_per_A: np.ndarray, q_per_A: np.ndarray,
                           chi_deg: np.ndarray, *, theta_rad: float, tilt_rad: float, sample_orientation: int,
                           delta: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Stitch's refracted (|q|, detector chi) of each pixel above the horizon (DESIGN §3.5; R-a..R-d qualified).

    The normal component of q moves by k0 [Re q1(ai) - sin ai + Re q1(af) - sin af] (the shared kernel; k0 from the
    mapping wavelength, R-a; physical angles in sines, no floor, R-b; the exact passive root, R-d); the measured q
    vector moves along the sample normal by that much, in pyFAI's lab frame, and |q| and the detector chi (R-c: the
    existing convention, projected) are pyFAI's own values plus their change, so delta = beta = 0 returns them exactly.
    Pixels at or below the horizon are the caller's to exclude."""
    k0 = 2.0 * np.pi / (float(fi.wavelength) * 1.0e10)  # per Angstrom, from the mapping wavelength
    pos = fi.position_array(shape, corners=False)
    (qx, qy, qz), (mx, my, mz) = moved_q_vector(
        pos[..., 2], pos[..., 1], pos[..., 0], q_oop_per_A, k0, theta_rad=theta_rad, tilt_rad=tilt_rad,
        sample_orientation=sample_orientation, delta=delta, beta=beta)
    q_new = np.asarray(q_per_A, dtype=np.float64) + (np.sqrt(mx * mx + my * my + mz * mz)
                                                       - np.sqrt(qx * qx + qy * qy + qz * qz))
    turn = np.degrees(np.arctan2(qx * my - qy * mx, qx * mx + qy * my))
    chi_new = np.asarray(chi_deg, dtype=np.float64) + turn
    # Keep pyFAI's measured branch. A wrap matters to Stitch's linear histograms.
    low = -180.0 if fi.chiDiscAtPi else 0.0
    moved = turn != 0.0
    np.add(chi_new, 360.0, out=chi_new, where=moved & (chi_new < low))
    np.subtract(chi_new, 360.0, out=chi_new, where=moved & (chi_new > low + 360.0))
    return q_new, chi_new


def refraction_shift(q_oop: np.ndarray, k0: float, *, sin_incidence: float, delta: float, beta: float) -> np.ndarray:
    """Each pixel's refracted move of its normal q component, k0 [Re q1(ai) - sin ai + Re q1(af) - sin af] (the shared
    kernel; ``q_oop`` and ``k0`` in one inverse length, sin af = q_oop / k0 - sin ai): the exit part only above the
    horizon, both exactly zero for delta = beta = 0. The one owner native Stitch and XU move their q vectors by."""
    from xrd_tools.corrections.grazing import refracted_normal_sine  # noqa: PLC0415
    si = float(sin_incidence)
    sf = np.asarray(q_oop, dtype=np.float64) / k0 - si
    shift = np.zeros(np.shape(sf), dtype=np.float64)
    up = sf > 0.0
    if np.any(up):
        shift[up] = refracted_normal_sine(sf[up], delta, beta) - sf[up]
    shift += float(refracted_normal_sine(si, delta, beta)) - si
    shift *= k0
    return shift


def moved_q_vector(x: np.ndarray, y: np.ndarray, z: np.ndarray, q_oop: np.ndarray, k0: float, *, theta_rad: float,
                   tilt_rad: float, sample_orientation: int, delta: float,
                   beta: float) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Each pixel's measured q vector and its refracted move, in pyFAI's lab frame (pixel positions x, y, z from the
    sample; ``q_oop`` and ``k0`` in one inverse length): the normal component moves by k0 [Re q1(ai) - sin ai +
    Re q1(af) - sin af] along the documented sample normal (the shared kernel; zero for delta = beta = 0). The one
    owner of the moved vector: Stitch's histogram provider and the native refracted detector chi
    (``refracted_detector_chi_unit``) use it."""
    ct, st = float(np.cos(tilt_rad)), float(np.sin(tilt_rad))
    si = float(np.sin(theta_rad)) * ct
    shift = refraction_shift(q_oop, k0, sin_incidence=si, delta=delta, beta=beta)
    r = np.sqrt(x * x + y * y + z * z)
    qx, qy, qz = k0 * x / r, k0 * y / r, k0 * (z / r - 1.0)
    n_x, n_y = _UNORIENT[int(sample_orientation)](-st, float(np.cos(theta_rad)) * ct)  # the normal on the detector
    n_z = -float(np.sin(theta_rad)) * ct
    return (qx, qy, qz), (qx + shift * n_x, qy + shift * n_y, qz + shift * n_z)


def refracted_detector_chi_unit(delta: float, beta: float) -> Any:
    """Stitch's refracted detector chi as a private pyFAI fiber unit, in degrees (GI-CORRECTIONS-1222 T3): pyFAI's own
    chi of each pixel plus the detector-plane turn of its moved q vector (``moved_q_vector``) at the unit's pose,
    kept on pyFAI's measured branch at pi (MultiGeometry's); pyFAI's chi exactly where nothing moves (zero optics).
    A native Stitch 2D's map and an I(q) chi window bin on it. Its stock NumExpr evaluations take the shared lock."""
    from pyFAI.units import UnitFiber, get_unit_fiber, to_unit  # noqa: PLC0415

    from xrd_tools.integrate.gid import _refraction_tag  # noqa: PLC0415
    from xrd_tools.integrate.pyfai_numexpr import PYFAI_NUMEXPR_LOCK  # noqa: PLC0415
    delta, beta = float(delta), float(beta)
    stock_chi = to_unit("chi_rad")

    def equation(x, y, z, wavelength=None, incident_angle=0.0, tilt_angle=0.0, sample_orientation=1):
        q_oop_unit = get_unit_fiber("qoop_nm^-1", incident_angle=float(incident_angle), tilt_angle=float(tilt_angle),
                                    sample_orientation=int(sample_orientation))
        with PYFAI_NUMEXPR_LOCK:
            chi = np.array(stock_chi.equation(x, y, z, wavelength), dtype=np.float64)
            q_oop = np.array(q_oop_unit.equation(x, y, z, wavelength), dtype=np.float64)
        k0 = 2.0 * np.pi / (float(wavelength) * 1.0e9)  # per nm, as the stock q_oop
        (qx, qy, _qz), (mx, my, _mz) = moved_q_vector(
            np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), np.asarray(z, dtype=np.float64), q_oop,
            k0, theta_rad=float(incident_angle), tilt_rad=float(tilt_angle), sample_orientation=sample_orientation,
            delta=delta, beta=beta)
        turn = np.arctan2(qx * my - qy * mx, qx * mx + qy * my)
        moved = turn != 0.0
        out = chi + turn
        np.add(out, 2.0 * np.pi, out=out, where=moved & (out <= -np.pi))
        np.subtract(out, 2.0 * np.pi, out=out, where=moved & (out > np.pi))
        return out

    unit = UnitFiber(f"chidet_{_refraction_tag(delta, beta)}_deg", scale=180.0 / np.pi,
                     label="Refracted detector chi (deg)", equation=equation, short_name="chi", unit_symbol="degree",
                     period=360.0, incident_angle=0.0, tilt_angle=0.0, sample_orientation=1, positive=False)
    unit.locks_numexpr = True  # the project fiber integrator then leaves its own evaluation outside the lock
    return unit


def _as_fiber(ai: Any) -> Any:
    """Promote a pyFAI integrator to a ``FiberIntegrator`` with the same geometry.

    ``FiberIntegrator`` *is* an ``AzimuthalIntegrator`` (same dist/poni/rot/detector/
    wavelength) — we only need its GI unit machinery for the per-pixel αf and q_oop
    maps, so a plain integrator is rebuilt as a fiber one without changing geometry.
    """
    from pyFAI.integrator.fiber import FiberIntegrator  # noqa: PLC0415
    if isinstance(ai, FiberIntegrator):
        return ai
    fiber = FiberIntegrator(
        dist=ai.dist, poni1=ai.poni1, poni2=ai.poni2,
        rot1=ai.rot1, rot2=ai.rot2, rot3=ai.rot3,
        detector=ai.detector, wavelength=ai.wavelength)
    fiber.auto_gc = False  # no pyFAI gc.collect() on each geometry change (CI-VIEWERS-HANG-128)
    if not ai.chiDiscAtPi:
        fiber.setChiDiscAtZero()
    return fiber


def pyfai_gi_q_frames(
    images: Iterable[np.ndarray],
    integrators: Iterable[Any],
    *,
    gi: Any,
    incident_angles_deg: Iterable[float],
    sample_orientation: int = 1,
    tilt_deg: float = 0.0,
    gi_exit_angle_convention: str = "xdart_reflection_qoop_v1",
    corrections: Any = None,
    mask: np.ndarray | None = None,
    normalization: Iterable[float] | None = None,
) -> Iterator[Any]:
    """``pyfai_hist`` **grazing-incidence** q-provider — like :func:`pyfai_q_frames`
    but applies a :class:`~xrd_tools.corrections.grazing.GICorrectionStack`.

    Per pixel: the GI intensity factors (footprint·Fresnel·absorption) multiply into
    the ``Σnorm`` weight once, as Int's terms of the stack's shared spec (``gi.to_spec()``) at the
    frame's pose (GI-CORRECTIONS-1222 T2a, T2b: the physical incidence asin(sin θ cos t) and exit
    angles of the pose projection, the optics at the stack's own ``energy_eV``; a newly invalid weight
    on an eligible pixel refuses); ``gi.gi_normalization`` is not also applied. If ``gi.refraction``
    the q-map is rewritten (a position correction).  The per-pixel exit
    angle αf is reconstructed by xdart from pyFAI's q-oop map and the exact
    frame-integrator wavelength.  pyFAI's version-specific exit-angle map is
    deliberately not consulted.  Per-frame αi (degrees) is
    ``incident_angles_deg`` (one per frame, from
    ``Diffractometer.to_pyfai_per_frame(...)['incident_angle']``).

    ⚠ The GI sample geometry (``sample_orientation``/``tilt_deg``) + the P2b
    composition signs are **pending real-data (GIXSGUI) validation** — the per-pixel
    αf/q_z maps are pyFAI's (gate-checked), but the absolute correction direction is
    not yet confirmed against a worked GI example.  Length validation is lazy
    because this is a streaming generator; :func:`stitch_q_grid` / ``run_stitch``
    consume it fully and therefore enforce the checks.
    """
    import pyFAI.units as U  # noqa: PLC0415
    from xrd_tools.corrections.grazing import (  # noqa: PLC0415
        GI_EXIT_ANGLE_CONVENTION,
        corrected_weight_faults,
        gi_frame_terms,
        validate_gi_exit_angle_convention,
    )

    if gi is None:
        raise ValueError("pyfai_gi_q_frames requires a GICorrectionStack (gi=)")
    convention = validate_gi_exit_angle_convention(gi_exit_angle_convention)
    if convention != GI_EXIT_ANGLE_CONVENTION:
        raise ValueError(
            "legacy GI exit-angle science cannot be rerun under the current "
            "pyFAI runtime; rerun raw science with xdart_reflection_qoop_v1"
        )
    inc = np.asarray(list(incident_angles_deg), dtype=float)
    if not np.all(np.isfinite(inc)):
        raise ValueError(
            "pyfai_gi_q_frames: non-finite incident angle(s) at "
            f"{np.flatnonzero(~np.isfinite(inc)).tolist()}")

    tilt_rad = float(np.radians(tilt_deg))
    so = int(sample_orientation)
    spec = gi.to_spec()  # the stack's shared spec: the one set of factors this adapter applies
    if spec.optical and gi.energy_eV is None:
        raise ValueError("GICorrectionStack.energy_eV is required")
    count = 0
    for i, ai, img, mon in _iter_image_integrator_pairs(
        images, integrators, normalization, who="pyfai_gi_q_frames"
    ):
        count += 1
        if i >= len(inc):
            raise ValueError(
                f"pyfai_gi_q_frames: {len(inc)} incident angle(s) for at least "
                f"{count} images — need exactly one αi per frame")
        shape = np.asarray(img).shape
        air = float(np.radians(inc[i]))
        fi = _as_fiber(ai)
        # populate the fiber geometry cache so the unit maps recompute for this αi
        fi.reset_integrator(incident_angle=air, tilt_angle=tilt_rad,
                            sample_orientation=so)
        qoop_u = U.get_unit_fiber("qoop_A^-1", incident_angle=air,
                                  tilt_angle=tilt_rad, sample_orientation=so)
        q_oop = np.asarray(fi.array_from_unit(shape, "center", qoop_u), dtype=float)
        # Int's terms at this frame's pose (its optics at the stack's own energy, never the projection wavelength's)
        terms = gi_frame_terms(spec, fi, theta_deg=float(inc[i]), tilt_deg=float(tilt_deg), sample_orientation=so,
                               shape=shape, energy_eV=None if gi.energy_eV is None else float(gi.energy_eV),
                               role="stitch_hist")
        q = np.asarray(fi.qArray(shape=shape), dtype=float) / 10.0
        chi = np.degrees(np.asarray(fi.chiArray(shape=shape), dtype=float))
        # base normalization (solid angle/polarization) × the GI intensity weight
        if corrections is not None:
            w = np.asarray(corrections.normalization(fi, shape), dtype=float)
        else:
            w = np.ones(shape, dtype=float)
        base = w
        w = w * float(terms.footprint_factor)
        if terms.optical is not None:
            w = w * terms.optical
        excluded = (np.zeros(shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool))
        if terms.horizon is not None:
            excluded = excluded | terms.horizon
        # a weight the factors made invalid on a pixel still eligible refuses (an invalid base weight stays the
        # accumulator's to drop, as before)
        if np.any(corrected_weight_faults(None, w) & ~excluded & np.isfinite(base) & (base > 0)):
            raise ValueError("a GI correction weight is nonpositive or not finite on an admitted pixel")
        del base
        if mask is not None:
            w = np.where(np.asarray(mask, dtype=bool), 0.0, w)
        refraction = bool(getattr(gi, "refraction", False))
        if refraction or getattr(gi, "fresnel", False) or getattr(gi, "absorption", False):
            # GI-CORRECTIONS-1222 (R1): a pixel at or below the horizon (its physical exit sine) enters neither the
            # accumulation nor the automatic range scout
            horizon = ~(np.asarray(q_oop, dtype=float) / (2.0 * np.pi / (float(fi.wavelength) * 1.0e10))
                        - np.sin(air) * np.cos(tilt_rad) > 0.0)
            if terms.horizon is not None:
                horizon |= terms.horizon
            if refraction:
                film = gi.optical_constants_at(gi.energy_eV)
                q, chi = refracted_stitch_q_chi(fi, shape, q_oop, q, chi, theta_rad=air, tilt_rad=tilt_rad,
                                                sample_orientation=so, delta=float(film.delta),
                                                beta=float(film.beta))
            q, chi, w = (np.where(horizon, np.nan, value) for value in (q, chi, w))
        signal = np.asarray(img, dtype=float)
        if mon is not None:
            signal = signal / mon
        yield q, chi, signal, w
    if len(inc) != count:
        raise ValueError(
            f"pyfai_gi_q_frames: {len(inc)} incident angle(s) for {count} "
            "images — need exactly one αi per frame")


def xu_q_frames(
    images: Iterable[np.ndarray],
    mapper: Any,
    angles: Any,
    energy: float,
    *,
    UB: np.ndarray | None = None,
    weight: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    normalization: Iterable[float] | None = None,
) -> Iterator[Any]:
    """``xu_hist`` q-provider: per-frame ``(|q|_Å⁻¹, χ_deg, signal, weight)`` from
    the **xrayutilities** geometry (``PixelQMap`` → ``Ang2Q.area``).

    The cartesian per-pixel ``(qx, qy, qz)`` are RSM's (the SAME ``pixel_q`` call,
    so RSM and the stitch share one geometry); this projects them to the
    ``(|q|, χ)`` the histogram merge :func:`stitch_q_grid` bins.  ``angles`` is
    the per-circle angle list (from
    :func:`~xrd_tools.core.geometry.assemble_circle_angles`); ``weight`` is the
    per-pixel ``Σnorm`` weight (e.g. from a CorrectionStack), ``None`` → ones.

    This is the dead-but-proven provider so the deferred ``xu_hist`` stitch
    backend (P3c) is pure wiring.  ``|q|`` (the vector magnitude) is convention-
    free and gate-checked.  ⚠ **χ is the q-vector azimuth** ``atan2(qz, qy)`` —
    PENDING validation against pyFAI ``chiArray`` (the P3c real-data gate: xu_hist
    χ must match pyfai_hist); do not treat the azimuth as final until then.
    """
    images = list(images)
    mon = None
    if normalization is not None:
        mon = np.asarray(list(normalization), dtype=float)
        if len(mon) != len(images):
            raise ValueError(
                f"xu_q_frames: {len(mon)} monitor/normalization values for "
                f"{len(images)} images")
        bad = ~np.isfinite(mon) | (mon <= 0)
        if bad.any():
            raise ValueError(
                "stitch monitor/normalization has invalid value(s) (non-finite "
                f"or <= 0) at frame index/indices {np.flatnonzero(bad).tolist()}: "
                f"{mon[bad].tolist()}")

    stack = np.stack([np.asarray(im, dtype=float) for im in images], axis=0)
    qx, qy, qz = mapper.pixel_q(angles, energy, UB=UB, image_shape=stack.shape)
    qx = np.asarray(qx, dtype=float)
    qy = np.asarray(qy, dtype=float)
    qz = np.asarray(qz, dtype=float)
    qmag = np.sqrt(qx ** 2 + qy ** 2 + qz ** 2)          # |q|, convention-free
    chi = np.degrees(np.arctan2(qz, qy))                  # ⚠ azimuth — P3c-gated
    for i in range(len(images)):
        img = stack[i]
        if weight is not None:
            w = np.broadcast_to(np.asarray(weight, dtype=float), img.shape).astype(
                float, copy=True)
        else:
            w = np.ones(img.shape, dtype=float)
        if mask is not None:
            w = np.where(np.asarray(mask, dtype=bool), 0.0, w)
        signal = img / mon[i] if mon is not None else img
        yield qmag[i], chi[i], signal, w


__all__ = ["pyfai_gi_q_frames", "pyfai_q_frames", "stitch_q_grid", "xu_q_frames"]
