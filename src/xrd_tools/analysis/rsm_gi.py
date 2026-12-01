"""RSM's grazing-incidence geometry (GI-CORRECTIONS-1222 stage 7, DESIGN 3.0 and section 10 row M2).

Each frame's physical surface normal and each pixel's scattered direction come from RSM's own configured geometry, in
xrayutilities' lab basis (x up, y along the beam), the circles as they physically turn:

- the normal is sample z, the HXRD surface reference of psic's SURFACE frame, turned by the mapper's own sample
  circles (the instrument record's directions, 17-2's reversed circles included), each reading minus its zero offset;
- the rays are each pixel's elastic scattered direction, k_out = q + k_in, with the sample circles at their zeros (an
  identity sample rotation) and the mapper's mount, detector offsets, energy offset and ROI.

17-2's mirror (``PixelQMap.mirror``) is the HKL frame's handedness: it applies neither to the normal nor to the rays.
A geometry whose beam or surface reference is not psic's SURFACE frame defines no surface normal and refuses by name,
as Stitch's xrayutilities GI does (``XU_GI_FRAME_UNSUPPORTED``).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

#: psic's SURFACE frame, the frame GI is defined in: the beam along lab y, the surface reference sample z
_SURFACE_BEAM = (0.0, 1.0, 0.0)
_SURFACE_REFERENCE = (0.0, 0.0, 1.0)


def _surface_frame(mapper) -> np.ndarray:
    """The beam direction of ``mapper``'s geometry, or the named refusal when it is not psic's SURFACE frame."""
    diffractometer = mapper.diff_config
    beam = tuple(float(value) for value in diffractometer.r_i)
    reference = tuple(float(value) for value in diffractometer.hxrd_q)
    if beam != _SURFACE_BEAM or reference != _SURFACE_REFERENCE:
        from xrd_tools.analysis.rsm_operation import RSMOperationRefused  # noqa: PLC0415
        raise RSMOperationRefused(
            "RSM_GI_SURFACE_NORMAL_UNDEFINED",
            "GI corrections need psic's SURFACE frame (the beam along y, the surface reference sample z); this "
            "geometry defines no physical surface normal")
    return np.asarray(_SURFACE_BEAM, dtype=np.float64)


def _circle_turn(direction: str, degrees: float) -> np.ndarray:
    """The turn of one circle whose direction xrayutilities writes as 'x+', 'z-', ... (Stitch's own rotation)."""
    from xrd_tools.integrate.stitch_gi import _rotation  # noqa: PLC0415
    if type(direction) is not str or len(direction) != 2 or direction[0] not in "xyz" or direction[1] not in "+-":
        raise ValueError(f"an RSM circle direction must be xrayutilities' axis and sense, not {direction!r}")
    return _rotation("xyz".index(direction[0]), 1 if direction[1] == "+" else -1, degrees)


def rsm_gi_normals(mapper, sample_angles) -> np.ndarray:
    """Each frame's unit surface normal, (N, 3), from ``sample_angles``: the four sample circles' readings (mu, eta,
    chi, phi; arrays of N), turned outermost first, each minus the mapper's zero offset for its circle."""
    _surface_frame(mapper)
    angles = [np.atleast_1d(np.asarray(value, dtype=np.float64)) for value in sample_angles]
    if len(angles) != 4 or len({value.shape for value in angles}) != 1 or angles[0].ndim != 1:
        raise ValueError("RSM GI normals need the four sample circles' readings, one array of frames each")
    if not all(np.all(np.isfinite(value)) for value in angles):
        raise ValueError("RSM GI sample angles must be finite")
    circles = tuple(mapper.diff_config.sample_circles)
    offsets = tuple(float(value) for value in mapper.angle_offsets[:4]) if mapper.angle_offsets else (0.0,) * 4
    normals = np.empty((angles[0].shape[0], 3), dtype=np.float64)
    for frame in range(angles[0].shape[0]):
        normal = np.asarray(_SURFACE_REFERENCE, dtype=np.float64)
        for direction, values, offset in reversed(tuple(zip(circles, angles, offsets))):
            normal = _circle_turn(direction, float(values[frame]) - offset) @ normal
        normals[frame] = normal / np.linalg.norm(normal)
    return normals


def rsm_gi_rays(mapper, detector_angles, energy, *, roi=None, runtime_session=None, rows=None) -> np.ndarray:
    """Each pixel's unit scattered direction, (N, rows, columns, 3), for the detector circles' readings
    ``detector_angles`` (nu, del; arrays of N) at the recorded ``energy`` (eV; the mapper adds its energy offset): the
    elastic k_out = q + k_in of the mapper's own pixel map, the sample circles at their zeros and no HKL mirror. ``roi``
    and ``rows`` are ``PixelQMap.pixel_q``'s."""
    beam = _surface_frame(mapper)
    nu, delta = (np.atleast_1d(np.asarray(value, dtype=np.float64)) for value in detector_angles)
    if nu.shape != delta.shape or nu.ndim != 1:
        raise ValueError("RSM GI rays need nu and del readings, one array of frames each")
    offsets = tuple(float(value) for value in mapper.angle_offsets[:4]) if mapper.angle_offsets else (0.0,) * 4
    # the sample angles at their offsets: ``area_angles`` subtracts them, so the sample frame is the lab
    sample = tuple(np.full(nu.shape, offset) for offset in offsets)
    physical = replace(mapper, mirror=False) if mapper.mirror else mapper
    if runtime_session is None:
        from xrd_tools.core.geometry.xu_runtime import xu_runtime_session  # noqa: PLC0415
        with xu_runtime_session() as session:
            return rsm_gi_rays(mapper, detector_angles, energy, roi=roi, runtime_session=session, rows=rows)
    xu_module, _numpy = runtime_session.active_modules()
    k0 = 2.0 * np.pi / float(xu_module.en2lam(float(mapper.mapped_energy(energy))))
    qx, qy, qz = physical.pixel_q((*sample, nu, delta), energy, UB=np.eye(3), roi=roi,
                                  runtime_session=runtime_session, rows=rows)
    rays = np.stack((np.asarray(qx, dtype=np.float64), np.asarray(qy, dtype=np.float64),
                     np.asarray(qz, dtype=np.float64)), axis=-1)
    del qx, qy, qz
    rays += k0 * beam
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    return rays
