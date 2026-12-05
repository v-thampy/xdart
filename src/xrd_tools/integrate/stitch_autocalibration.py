"""Automatic stacked-arm refinement from a calibrant scan (MultiGeometry Stitch).

The refinement starts from an existing stacked (del-on-nu) calibration. Ring
points are extracted from frames spread over the scan's angle grid with pyFAI's
own ring finder (``SingleGeometry.extract_cp``, the machinery pyFAI-calib2
uses), seeded by that calibration. Dropped frames are excluded with the shared
screen (:mod:`xrd_tools.integrate.frame_screen`): the beam monitor does not see a
frame whose detector counts collapsed.

The arm is refined with and without the detector-mount/sample-offset
extension. Leave-one-nu-row-out validation decides whether the extension is
kept: each nu row is predicted from a fit to the other rows, and the extension
must reduce the held-out error by ``min_improvement``. A single detector arm
(fourc/twoc 2θ, one circle held at zero) is one row and keeps the five-parameter arm. The geometry is fitted
on the calibrant only; never run this on sample data, whose peaks can move and
broaden with angle for physical reasons.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import gc
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import threading
import time

import numpy as np

from xrd_tools.core.energy import calibration_recorded_energy_eV
from xrd_tools.core.geometry import Diffractometer, ImageOrientation
from xrd_tools.integrate.frame_screen import FrameScreenPolicy, screen_totals
from xrd_tools.integrate.refine import ControlFrame, refine_stacked_arm
from xrd_tools.integrate.stitch_calibration import (
    CalibrationFit, _exact_source, _mg_detector_config, bound_contact_note, calibration_image_identity,
    fit_point_residuals, source_frame_choices,
)

_SOURCE_MOTORS = (('del_angle', 'del'), ('nu_angle', 'nu'))
#: Calibration excludes partial frames as well as empty ones.
_CALIBRATION_SCREEN = FrameScreenPolicy(exclude='partial')


@dataclass(frozen=True)
class ScanRingPoints:
    """Automatically extracted control points and the frames behind them."""

    controls: tuple[ControlFrame, ...]
    frames: tuple[dict, ...]
    excluded: tuple[dict, ...]
    calibrant: object
    coverage: dict
    screening_bypassed_labels: tuple[int, ...] = ()
    #: CALIBRATION-HOT-PIXELS-1229: the scan's hot and dead pixels left out, as (row, column) in the oriented image, and
    #: the policy that found them (None: none was asked for)
    bad_pixels: tuple[tuple[int, int], ...] = ()
    bad_pixel_policy: object = None


def _row_of(nu_motor, del_motor):
    """A frame's row: its outer circle (nu) on psic's arm. A single arm (one circle held at
    zero) is one row, whichever circle moves."""
    if nu_motor is None or del_motor is None:
        return lambda motors: 0.0
    return lambda motors: float(motors[nu_motor])


def _arm_motors(arm):
    """The scan motors an arm reads (del, nu), without a circle it holds at zero."""
    return tuple(motor for motor in (arm.del_motor, arm.nu_motor) if motor is not None)


def stratified_frame_indices(rows, count, nu_motor, del_motor):
    """Choose frames from every nu row first, then spread the rest over the angles.

    Each nu row gets an equal share of the budget, centred and evenly spaced in
    del; the remainder goes to the frames farthest from those already chosen.
    When the budget is smaller than the number of rows, evenly spaced rows get
    one frame each, and the returned coverage says how many rows were reached.
    A single arm (one motor ``None``) is one row, spread over its moving circle.
    """
    row_of = _row_of(nu_motor, del_motor)
    along = del_motor if del_motor is not None else nu_motor
    groups = {}
    for index, motors, _energy in rows:
        groups.setdefault(round(row_of(motors), 6), []).append(
            (float(motors[along]), int(index)))
    keys = sorted(groups)
    count = int(count)
    if count < 1 or not keys:
        raise ValueError('choose at least one frame from a nonempty scan')
    kept = keys if count >= len(keys) else sorted(
        {keys[int(i)] for i in np.round(np.linspace(0, len(keys) - 1, count))})
    share = max(1, count // len(kept))
    chosen = []
    for key in kept:
        group = sorted(groups[key])
        k = min(share, len(group))
        picks = np.unique(np.round((np.arange(k) + 0.5) * len(group) / k - 0.5).astype(int))
        chosen += [group[i][1] for i in picks]
    order = [int(row[0]) for row in rows]
    values = np.array([[float(row[1][name]) for name in (del_motor, nu_motor) if name is not None]
                       for row in rows])
    spans = np.ptp(values, axis=0)
    values = (values - values.min(axis=0)) / np.where(spans > 0, spans, 1.0)
    position = {index: k for k, index in enumerate(order)}
    distance = np.min(np.sum((values[:, None] - values[[position[i] for i in chosen]][None]) ** 2,
                             axis=2), axis=1)
    distance[[position[i] for i in chosen]] = -1.0
    while len(chosen) < min(count, len(order)):
        k = int(np.argmax(distance))
        chosen.append(order[k])
        distance = np.minimum(distance, np.sum((values - values[k]) ** 2, axis=1))
        distance[[position[i] for i in chosen]] = -1.0
    return tuple(sorted(chosen)), {'nu_rows_available': len(keys), 'nu_rows_selected': len(kept)}


def _seed(geometry, source_motors):
    if isinstance(geometry, Mapping):
        record = json.loads(json.dumps(geometry))
    else:
        record = json.loads(Path(geometry).read_text())
    diff = Diffractometer.from_pyfai_goniometer(record, source_motors=dict(source_motors))
    if diff.stacked_arm is None or diff.calibration is None:
        raise ValueError('automatic refinement starts from a stacked (del-on-nu) or single-arm calibration')
    if diff.calibration.parallax is True:
        raise ValueError('automatic refinement does not yet support parallax-corrected calibrations')
    digest = hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return record, diff, digest


def _calibrant(name, wavelength_m):
    from xrd_tools.integrate.calibration import pyfai_calibrant  # noqa: PLC0415
    calibrant = pyfai_calibrant(name) if isinstance(name, str) else name
    calibrant.wavelength = float(wavelength_m)
    return calibrant


def _ring_indices(calibrant, wavelength_m):
    """Map extract_cp ring numbers (unique 2-theta order) to d-spacing indices."""
    tth = np.unique(np.array([t for t in calibrant.get_2th() if t is not None], dtype=float))
    q_ring = 4e-10 * math.pi / wavelength_m * np.sin(tth / 2)
    q_d = 2 * math.pi / np.asarray(calibrant.dspacing, dtype=float)
    index = np.array([int(np.argmin(np.abs(q_d - q))) for q in q_ring], dtype=int)
    if index.size and np.max(np.abs(q_d[index] - q_ring) / q_ring) > 1e-9:
        raise ValueError('calibrant ring order is inconsistent with its d-spacings')
    return index


_LOG = logging.getLogger(__name__)
#: XDART_DEBUG_CALIBRATION_GC=1 logs each ring search's pyFAI SingleGeometry construction and every garbage
#: collection, with its thread (NEXT-129-SMALL-FIXES finding H: a calibration worker's gc.collect() hung a GUI test run)
_GC_DEBUG_ENV = 'XDART_DEBUG_CALIBRATION_GC'
_gc_debug_callback = None


def _gc_debug(event, **fields):
    """One structured debug line: the event, its thread and a monotonic time, then its fields."""
    _LOG.warning('calibration-gc %s thread=%s t=%.6f %s', event, threading.current_thread().name, time.monotonic(),
                 ' '.join(f'{key}={value}' for key, value in fields.items()))


def _gc_debug_enabled():
    """Whether XDART_DEBUG_CALIBRATION_GC is set; the first time it is, every collection is logged from then on."""
    global _gc_debug_callback
    if not os.environ.get(_GC_DEBUG_ENV):
        return False
    if _gc_debug_callback is None:
        def _gc_debug_callback(phase, info):
            _gc_debug(f'collect-{phase}', **info)
        gc.callbacks.append(_gc_debug_callback)
    return True


_QUIET_REFINEMENT = None


def _quiet_refinement():
    """pyFAI's GeometryRefinement, whose parameter changes never run ``gc.collect()`` (made once, on first use)."""
    global _QUIET_REFINEMENT
    if _QUIET_REFINEMENT is None:
        from pyFAI.geometryRefinement import GeometryRefinement  # noqa: PLC0415

        class QuietGeometryRefinement(GeometryRefinement):
            """Never collects garbage: its constructor sets its PONI before any caller could turn auto_gc off."""

            def collect_garbage(self, collect_garbage=None):
                return None

        _QUIET_REFINEMENT = QuietGeometryRefinement
    return _QUIET_REFINEMENT


def _single_geometry(label, image, calibrant, integrator):
    """``pyFAI.goniometer.SingleGeometry(label, image=image, calibrant=calibrant, geometry=integrator)``, built as its
    constructor builds it, with a refinement that never collects garbage.

    pyFAI builds the refinement from ``integrator.get_config()``, which does not carry ``auto_gc``, and its PONI setters
    then ran two full ``gc.collect()`` for every frame on the calibration worker (NEXT-129-SMALL-FIXES finding H: about
    12 s a Refine, the first collection freeing 10,949 objects; CI-VIEWERS-HANG-128 turned collection off on
    xrd_tools' own integrators). Turning ``auto_gc`` off on the finished object would be too late.
    """
    from pyFAI.detectors import detector_factory  # noqa: PLC0415
    from pyFAI.goniometer import SingleGeometry  # noqa: PLC0415

    single = SingleGeometry.__new__(SingleGeometry)
    single.label, single.image, single.metadata = label, image, None
    single.calibrant, single.control_points, single.detector = calibrant, None, None
    config = integrator.get_config()
    if "detector" in config:
        single.detector = detector_factory(config["detector"], config.pop("detector_config", None))
        config["detector"] = single.detector
    config["calibrant"] = calibrant
    if calibrant.wavelength:
        config["wavelength"] = calibrant.wavelength
    for key in ("max_shape", "poni_version"):
        config.pop(key, None)
    single.geometry_refinement = _quiet_refinement()(**config)
    single.geometry_refinement.auto_gc = False
    if single.detector is None:
        single.detector = single.geometry_refinement.detector
    single.pos_function, single.massif = None, None
    return single


def _seeded_extract(geometry, index, points_per_degree):
    """pyFAI's ring points for one frame, reproducibly.

    pyFAI's massif draws its peak seeds with the global ``numpy.random.shuffle``;
    seeding it by the frame index makes a refinement repeatable (and independent
    of whatever used the global generator before). The caller's state is restored.
    """
    state = np.random.get_state()
    np.random.seed(index & 0xFFFFFFFF)
    try:
        return geometry.extract_cp(pts_per_deg=points_per_degree).getList()
    finally:
        np.random.set_state(state)


def _masked(valid, mask):
    """Leave out the calibration's mask (True: excluded), given in the oriented image."""
    if mask is not None:
        if np.shape(mask) != valid.shape:
            raise ValueError(f'the mask is {np.shape(mask)}, the oriented image {valid.shape}')
        valid &= ~mask
    return valid


def _calibration_pixels(source, index, orientation, conditioning, max_counts):
    """Value-mask original exposures before a confirmed point operation.

    The detector's invalid-pixel value (``UINT32_CEILING``: an Eiger's dead pixels, its own mask) is left out whatever
    the threshold (maintainer, 2026-10-08), as negative markers are below: it is no count, and one such pixel in a
    ring's band lifts pyFAI's cut there (the band's mean + std) above every real pixel.
    """
    from xrd_tools.core.invalid import UINT32_CEILING
    from xrd_tools.integrate.stitch_conditioning import condition_stitch_frame
    saturation = None if max_counts is None else max_counts + 1
    grouped = getattr(source, 'point_image_policy', None) is not None
    if grouped:
        def condition(native):
            image = condition_stitch_frame(native, conditioning, saturation)
            image[np.asarray(native) >= UINT32_CEILING] = np.nan
            if max_counts is not None:
                image[np.asarray(native) > max_counts] = np.nan
            return image
        image = source.load_point_frame(index, native_transform=condition)
    else:
        loader = getattr(source, 'load_native_frame', source.load_frame)
        native = np.asarray(loader(index))
        image = condition_stitch_frame(native, conditioning, saturation)  # off or absent: the counts, as floats
        image[native >= UINT32_CEILING] = np.nan
    return np.asarray(orientation.apply(image), dtype=np.float64), grouped


def _screen_scan_frames(exact, rows, diff, orientation, max_counts, frame_screen, cancelled, progress, mask=None,
                        conditioning=None):
    """Frames of the whole scan that the dropped-frame check excludes, before any selection."""
    from xrd_tools.integrate.multi import create_multigeometry_integrator_series_from_geometry
    from xrd_tools.sources import open_source  # noqa: PLC0415
    arm = diff.stacked_arm
    labels = [int(row[0]) for row in rows]
    if progress is not None:
        progress('Screening the scan', 0, len(labels))
    row_of = _row_of(arm.nu_motor, arm.del_motor)
    nu = [round(row_of(row[1]), 6) for row in rows]
    motors = {name: np.array([row[1][name] for row in rows], dtype=float) for name in _arm_motors(arm)}
    # The detector mask does not depend on the pose: one integrator supplies it.
    integrator = next(iter(create_multigeometry_integrator_series_from_geometry(
        diff, {name: values[:1] for name, values in motors.items()})))
    detector_mask = (None if integrator.detector.mask is None
                     else np.asarray(integrator.detector.mask, dtype=bool))
    source = open_source(exact)
    try:
        policy = getattr(source, 'point_image_policy', None)
        if policy is not None and policy.operation == 'difference':
            return []  # signed differences have no positive-count health statistic
        totals = []
        for index in labels:
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError('automatic refinement cancelled')
            image, grouped = _calibration_pixels(source, index, orientation, conditioning, max_counts)
            valid = np.isfinite(image) & (image >= 0)
            if detector_mask is not None and detector_mask.shape == image.shape:
                valid &= ~detector_mask
            if max_counts is not None and not grouped:
                valid &= image <= float(max_counts)
            valid = _masked(valid, mask)
            totals.append(float(image[valid].sum()))
            if progress is not None:
                progress('Screening the scan', len(totals), len(labels))
    finally:
        close = getattr(source, 'close', None)
        if close is not None:
            close()
    return [{'index': int(verdict.label), 'count_ratio': verdict.ratio,
             'reason': f'{verdict.status} frame: counts far below its nu-row neighbours'}
            for verdict in screen_totals(totals, labels, nu, frame_screen) if verdict.excluded]


def _scan_bad_pixels(exact, rows, diff, orientation, conditioning, max_counts, policy, cancelled):
    """CALIBRATION-HOT-PIXELS-1229: the scan's hot and dead pixels (``policy``), found once from its first Unchanged
    frames as the ring search reads them, the detector's gaps no one's neighbour, as Stitch finds them. Returns the
    policy taken (a scan of grouped Difference points looks for hot pixels only) and their mask, or None."""
    from xrd_tools.corrections.hot_pixels import first_frames_mask
    from xrd_tools.integrate.multi import create_multigeometry_integrator_series_from_geometry
    from xrd_tools.sources import open_source  # noqa: PLC0415
    first = rows[:1]  # the detector's mask does not depend on the pose
    motors = {name: np.array([row[1][name] for row in first], dtype=float) for name in _arm_motors(diff.stacked_arm)}
    detector = next(iter(create_multigeometry_integrator_series_from_geometry(diff, motors))).detector
    gaps = None if detector.mask is None else np.asarray(detector.mask, dtype=bool)
    source = open_source(exact)
    try:
        policy = policy.for_points(getattr(source, 'point_image_policy', None))

        def frames():
            for row in rows:
                if cancelled is not None and cancelled.is_set():
                    raise InterruptedError('automatic refinement cancelled')
                image, _grouped = _calibration_pixels(source, int(row[0]), orientation, conditioning, max_counts)
                if image.shape != tuple(detector.shape):  # the ring search's own refusal, before it
                    raise ValueError(f'frame {int(row[0])}: image shape differs from the calibration detector')
                yield image
        return policy, first_frames_mask(policy, frames(), invalid=gaps)
    finally:
        close = getattr(source, 'close', None)
        if close is not None:
            close()


def extract_scan_ring_points(spec, geometry, *, source_motors=_SOURCE_MOTORS, image_rotation=0,
                             calibrant='LaB6', frame_indices=None, max_frames=48,
                             points_per_degree=2.0, max_counts=None, frame_screen=_CALIBRATION_SCREEN,
                             cancelled=None, progress=None, mask=None, image_flip=False,
                             conditioning=None, bad_pixels=None) -> ScanRingPoints:
    """Extract calibrant ring points from frames across the scan's angle grid.

    Every frame of the scan is screened for dropped frames first, then frames
    are chosen among the rest. ``progress(stage, done, total)`` reports the
    screened frames and each frame's ring search. ``mask`` (True: left out) is
    the calibration's mask in the oriented image, applied with the detector's. Each image is turned by
    ``image_rotation`` and mirrored left-right by ``image_flip`` (its camera's transform into Stitch's frame).
    ``bad_pixels`` (a :class:`~xrd_tools.corrections.hot_pixels.BadPixelPolicy`; None: none) finds the scan's hot and
    dead pixels from its first frames first, and leaves them out of the screen and the ring search with the mask.
    """
    from xrd_tools.integrate.multi import create_multigeometry_integrator_series_from_geometry
    from xrd_tools.sources import open_source  # noqa: PLC0415

    record, diff, _digest = _seed(geometry, source_motors)
    arm = diff.stacked_arm
    wavelength = float(diff.calibration.poni.wavelength)
    recorded = calibration_recorded_energy_eV(record)  # an energy-refined seed: the scans recorded this one
    rows = source_frame_choices(spec, _arm_motors(arm))
    row_of = _row_of(arm.nu_motor, arm.del_motor)
    by_index = {row[0]: row for row in rows}
    orientation = ImageOrientation(rotation=image_rotation, flip_horizontal=bool(image_flip))
    turned = diff.calibration.turned_from  # a model turned by a quarter, its gaps by this turn (AUD-9 item 8)
    if turned is not None and (turned['image_rotation'], turned['image_flip']) != (orientation.rotation,
                                                                                  orientation.flip_horizontal):
        raise ValueError("the starting geometry's detector was turned for another camera than the Detector "
                         "panel's: start from a geometry made with this camera")
    exact = _exact_source(spec)
    # Screen every frame of the scan (cheap totals) before choosing, so each frame
    # is compared with all of its nu-row neighbours, not with a sparse selection.
    mask = None if mask is None else np.asarray(mask, dtype=bool)
    taken = found = None
    if bad_pixels is not None:
        taken, found = _scan_bad_pixels(exact, rows, diff, orientation, conditioning, max_counts, bad_pixels,
                                        cancelled)
    search = mask
    if found is not None and (mask is None or mask.shape == found.shape):  # another shape: the mask's own refusal
        search = found if mask is None else mask | found
    scan_excluded = _screen_scan_frames(exact, rows, diff, orientation, max_counts,
                                        frame_screen, cancelled, progress, search, conditioning)
    dropped = {item['index'] for item in scan_excluded}
    if frame_indices is None:
        selected, coverage = stratified_frame_indices(
            [row for row in rows if row[0] not in dropped],
            min(int(max_frames), len(rows) - len(dropped)), arm.nu_motor, arm.del_motor)
    else:
        selected = tuple(int(i) for i in frame_indices)
        if len(set(selected)) != len(selected) or any(i not in by_index for i in selected):
            raise ValueError('choose distinct frames from the selected scan')
        coverage = {'nu_rows_available': len({round(row_of(row[1]), 6) for row in rows}),
                    'nu_rows_selected': len({round(row_of(by_index[i][1]), 6) for i in selected})}
    if not 3 <= len(selected) <= 256:
        raise ValueError('automatic refinement needs 3-256 frames')
    for index in selected:
        energy = by_index[index][2]
        if energy is not None:
            from xrd_tools.core.energy import energy_eV_to_wavelength_m  # noqa: PLC0415
            if not math.isclose(float(energy), float(recorded), rel_tol=1e-3) if recorded is not None else \
                    not math.isclose(float(energy_eV_to_wavelength_m(energy)), wavelength, rel_tol=1e-3):
                raise ValueError(f'frame {index}: source energy and calibration wavelength differ')
    cal = _calibrant(calibrant, wavelength)
    ring_index = _ring_indices(cal, wavelength)
    motors = {name: np.array([by_index[i][1][name] for i in selected]) for name in _arm_motors(arm)}
    source = open_source(exact)
    try:
        policy = getattr(source, 'point_image_policy', None)
        bypassed = (tuple(int(row[0]) for row in rows)
                    if policy is not None and policy.operation == 'difference' else ())
        def pixels(index, integrator):
            image, grouped = _calibration_pixels(source, index, orientation, conditioning, max_counts)
            if image.shape != tuple(integrator.detector.shape):
                raise ValueError(f'frame {index}: image shape differs from the calibration detector')
            valid = np.isfinite(image)
            if not grouped:
                valid &= image >= 0
            if integrator.detector.mask is not None:
                valid &= ~np.asarray(integrator.detector.mask, dtype=bool)
            if max_counts is not None and not grouped:
                valid &= image <= float(max_counts)
            return image, _masked(valid, search)

        integrators = list(create_multigeometry_integrator_series_from_geometry(diff, motors))
        # An explicit selection may name a dropped frame; an automatic one never does.
        excluded = [item for item in scan_excluded if frame_indices is None or item['index'] in selected]
        keep = [k for k, index in enumerate(selected) if index not in dropped]
        controls, frames = [], []
        for done, k in enumerate(keep, 1):
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError('automatic refinement cancelled')
            if progress is not None:
                progress('Finding ring points', done - 1, len(keep))
            index, integrator = selected[k], integrators[k]
            image, valid = pixels(index, integrator)
            debug = _gc_debug_enabled()
            if debug:
                _gc_debug('single-geometry-start', frame=int(index), gc_enabled=gc.isenabled(),
                          counts=gc.get_count(), auto_gc=getattr(integrator, 'auto_gc', None))
            geometry_ = _single_geometry(int(index), np.where(valid, image, 0.0), cal, integrator)
            if debug:
                _gc_debug('single-geometry-end', frame=int(index),
                          refinement_auto_gc=getattr(geometry_.geometry_refinement, 'auto_gc', None))
            points = np.asarray(_seeded_extract(geometry_, int(index), float(points_per_degree)),
                                dtype=float).reshape(-1, 3)
            inside = ((points[:, 0] >= 0) & (points[:, 0] < image.shape[0])
                      & (points[:, 1] >= 0) & (points[:, 1] < image.shape[1]))
            points = points[inside]
            if not len(points):
                excluded.append({'index': int(index), 'reason': 'no ring points found', 'count_ratio': None})
                continue
            frame_motors = {name: float(motors[name][k]) for name in reversed(_arm_motors(arm))}
            controls.append(ControlFrame(points[:, 0], points[:, 1],
                                         ring_index[points[:, 2].astype(int)], frame_motors))
            frames.append({'index': int(index), 'motors': frame_motors, 'points': int(len(points)),
                           'raw_path': str(source.frame_for(index).source_path or exact.uri),
                           'image_sha256': calibration_image_identity(image)[1]})
    finally:
        close = getattr(source, 'close', None)
        if close is not None:
            close()
    if len(controls) < 3:
        raise ValueError('automatic refinement found ring points on fewer than three frames')
    left_out = () if found is None else tuple((int(row), int(col)) for row, col in np.argwhere(found))
    return ScanRingPoints(tuple(controls), tuple(frames), tuple(excluded), cal, coverage, bypassed, left_out, taken)


def _held_out(result, controls, calibrant, nu_motor, del_motor):
    """Residuals of a fitted arm on frames it did not see (sub-pixel positions)."""
    from xrd_tools.integrate.multi import create_multigeometry_integrator_series_from_geometry
    motors = {name: np.array([c.motors[name] for c in controls])
              for name in (nu_motor, del_motor) if name is not None}
    q_d = 2 * math.pi / np.asarray(calibrant.dspacing, dtype=float)
    out = []
    for control, integrator in zip(controls, create_multigeometry_integrator_series_from_geometry(
            result.diffractometer, motors)):
        q = integrator.qFunction(control.row_positions, control.col_positions) / 10.0
        out.append(np.asarray(q, dtype=float) - q_d[control.rings])
    return np.concatenate(out)


def _robust_sigma(values):
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def refine_arm_from_scan(spec, geometry, *, source_motors=_SOURCE_MOTORS, image_rotation=0,
                         calibrant='LaB6', frame_indices=None, max_frames=48, points_per_degree=2.0,
                         max_counts=None, frame_screen=_CALIBRATION_SCREEN, reject_outliers=4.5,
                         min_improvement=0.2, max_rms_q=0.03, cancelled=None,
                         progress=None, instrument_geometry=None, mask=None,
                         energy_bound_eV=None, bounds=None, distance_seed_m=None,
                         distance_bounds_m=None, image_flip=False, conditioning=None,
                         bad_pixels=None) -> CalibrationFit:
    """Refine a stacked-arm calibration from its calibrant scan, automatically.

    Returns a MultiGeometry :class:`CalibrationFit` for :func:`save_calibration_fit`.
    Its provenance records the extracted frames, the excluded frames and the
    held-out validation that chose between the five-parameter arm and the
    detector-mount/sample-offset extension. ``progress(stage, done, total)``
    reports frames read, frames searched and validation folds.
    ``instrument_geometry`` (which motor drives which circle) is recorded as given; a seed whose
    detector circles turn otherwise than its senses say is refused (the seed's motor scales carry
    the senses it was fitted with, and the refinement keeps them).
    ``mask`` (True: left out, in the oriented image) is kept out of the ring search;
    its SHA-256 is recorded. ``energy_bound_eV`` also refines the energy within that many eV
    of the scans' recorded one (as :func:`fit_calibration`).

    ``bounds`` (:class:`~xrd_tools.integrate.refine.ArmFitBounds`; None: its defaults) is taken by
    every validation fold and the final fit alike. A zero not typed there is the seed
    calibration's own (not 0), and a single arm's held angle is the seed's; the provenance's
    ``fit_bounds`` records them, where each came from, and where each parameter ended.
    ``distance_seed_m`` / ``distance_bounds_m`` (metres) replace the seed calibration's distance and
    its ±``bounds.distance_fraction`` box in every fit, as the guided fit takes them (Codex review F3);
    bounds that exclude the seed are refused, never widened.
    ``conditioning`` is Int's calibration-only pixel band, applied during screening and ring extraction;
    it never changes the source pixels. None/off preserves the prior extraction path.
    ``bad_pixels`` (a :class:`~xrd_tools.corrections.hot_pixels.BadPixelPolicy`; None: none) leaves the scan's hot and
    dead pixels out of the screen and the ring search (:func:`extract_scan_ring_points`); the provenance's
    ``automatic_refinement.bad_pixels`` records the rule and the pixels as [row, column] in the oriented image, apart
    from the mask's SHA-256.
    """
    from xrd_tools.core.geometry.stacked_arm import arm_senses, arm_signs
    from xrd_tools.integrate.refine import ArmFitBounds
    from xrd_tools.session.instrument import PSIC_AXES, InstrumentGeometry, signed_axis
    record, diff, digest = _seed(geometry, source_motors)
    arm = diff.stacked_arm
    senses = arm_senses(arm, diff.calibration.detector_config.get('orientation', 3))
    if instrument_geometry is not None:
        wanted = InstrumentGeometry.from_record(dict(instrument_geometry)).arm_senses()
        differ = [circle for circle, sense in senses.items() if wanted.get(circle, 1) != sense]
        if differ:
            raise ValueError('; '.join(
                f"the starting geometry turns {circle} about {signed_axis(PSIC_AXES[circle], senses[circle])}, "
                f"the Diffractometer about {signed_axis(PSIC_AXES[circle], wanted.get(circle, 1))}"
                for circle in differ) + ': start from a geometry fitted with these senses')
    held = None
    if arm.held is not None:  # its fixed pitch or yaw: offset = (signed scale) × angle
        signs = dict(zip(('nu', 'del'), arm_signs(diff.calibration.detector_config.get('orientation', 3))))
        held = getattr(arm, f'{arm.held}_offset') / (signs[arm.held] * math.pi / 180)
    bounds = (ArmFitBounds() if bounds is None else bounds).resolved(
        list(arm.motor_zeros()), seed_zeros=arm.motor_zeros(), seed_held=held)
    points = extract_scan_ring_points(
        spec, record, source_motors=source_motors, image_rotation=image_rotation, image_flip=image_flip,
        calibrant=calibrant, frame_indices=frame_indices, max_frames=max_frames,
        points_per_degree=points_per_degree, max_counts=max_counts,
        frame_screen=frame_screen, cancelled=cancelled, progress=progress, mask=mask, conditioning=conditioning,
        bad_pixels=bad_pixels)
    poni = diff.calibration.poni
    recorded = calibration_recorded_energy_eV(record)
    if energy_bound_eV is not None and recorded is not None:  # ± the recorded energy, not a refined seed's
        from xrd_tools.core.energy import energy_eV_to_wavelength_m  # noqa: PLC0415
        poni = replace(poni, wavelength=float(energy_eV_to_wavelength_m(float(recorded))))
    config = dict(diff.calibration.detector_config)

    def fit(controls, extended):
        return refine_stacked_arm(poni, controls, nu_motor=arm.nu_motor, del_motor=arm.del_motor,
                                  calibrant=points.calibrant, detector_config=config,
                                  extended=extended, reject_outliers=reject_outliers,
                                  beam_rotation=0., cancelled=cancelled,  # never the seed's: |q| cannot measure it
                                  energy_bound_eV=energy_bound_eV, bounds=bounds, senses=senses,
                                  distance_seed_m=distance_seed_m, distance_bounds_m=distance_bounds_m)

    controls = points.controls
    row_of = _row_of(arm.nu_motor, arm.del_motor)
    rows = sorted({round(row_of(c.motors), 6) for c in controls})
    validation = {'method': 'leave-one-nu-row-out', 'nu_rows': rows, 'min_improvement': min_improvement,
                  'coverage': dict(points.coverage)}
    chosen, reason = 'stacked', ''
    if arm.single:
        reason = 'a single detector arm holds one circle at zero: the extension does not apply'
    elif len(rows) < 4:
        reason = 'fewer than four nu rows: the extension cannot be validated'
        if points.coverage['nu_rows_selected'] < points.coverage['nu_rows_available']:
            reason += (f" (the frame budget reached {points.coverage['nu_rows_selected']} of "
                       f"{points.coverage['nu_rows_available']} nu rows)")
    else:
        held_out = {'stacked': [], 'stacked_extended': []}
        folds = []
        for row in rows:
            if progress is not None:
                progress('Validating models', len(folds), len(rows))
            train = [c for c in controls if round(row_of(c.motors), 6) != row]
            test = [c for c in controls if round(row_of(c.motors), 6) == row]
            fold = {'nu': row, 'points': int(sum(len(c.rows) for c in test))}
            for name, extended in (('stacked', False), ('stacked_extended', True)):
                trained = fit(train, extended)
                residual = _held_out(trained, test, points.calibrant, arm.nu_motor, arm.del_motor)
                held_out[name].append(residual)
                fold[name] = {'held_out_sigma_A^-1': _robust_sigma(residual), 'success': trained.success,
                              'at_bound': [key for key, row in trained.fit_bounds.items() if row['at_bound']]}
            folds.append(fold)
        sigma = {name: _robust_sigma(np.concatenate(parts)) for name, parts in held_out.items()}
        improvement = 1.0 - sigma['stacked_extended'] / sigma['stacked'] if sigma['stacked'] > 0 else 0.0
        validation.update({'held_out_sigma_A^-1': sigma, 'improvement': improvement, 'folds': folds})
        if improvement >= min_improvement:
            chosen = 'stacked_extended'
        else:
            reason = f'the extension improved held-out error by only {improvement:.0%}'
    if progress is not None:
        progress('Fitting', 0, 1)
    result = fit(controls, chosen == 'stacked_extended')
    if chosen == 'stacked_extended' and not result.success:
        reason = f'the extended fit was refused ({result.message})'
        chosen, result = 'stacked', fit(controls, False)
    validation.update({'chosen': chosen, 'reason': reason})
    if not result.success or result.rms_q > max_rms_q:
        raise ValueError(result.message or f'fit RMS {result.rms_q:.5g} exceeds {max_rms_q:g} Å⁻¹')
    calibration = result.diffractometer.calibration
    if diff.calibration.turned_from is not None:  # the seed's quarter-turned model travels on (AUD-9 item 8)
        calibration = replace(calibration, turned_from=diff.calibration.turned_from)
    asset = result.diffractometer.stacked_arm.to_pyfai_goniometer(calibration)
    asset['detector_config'] = _mg_detector_config(diff.calibration)
    energy = dict(result.energy_refinement)
    if energy or recorded is not None:  # the energy the scans recorded stays with the calibration
        asset['source_energy_eV'] = energy['recorded_eV'] if energy else float(recorded)
    source = {'uri': str(Path(spec.uri).resolve()), 'kind': spec.kind.value, 'entry': spec.entry,
              'options': json.loads(json.dumps(dict(spec.options), default=str))}
    provenance = {'frames': list(points.frames), 'rms_q_A^-1': result.rms_q,
                  'condition_number': result.condition_number, 'n_points': result.n_points,
                  'distance_seed_m': distance_seed_m,
                  'distance_bounds_m': None if distance_bounds_m is None else list(distance_bounds_m),
                  'fit_motor_scales': False,
                  'source_motors': {name: motor for name, motor in (('nu_angle', arm.nu_motor),
                                                                    ('del_angle', arm.del_motor))
                                    if motor is not None},
                  'image_rotation': int(image_rotation), **({'image_flip': True} if image_flip else {}),
                  'direct_beam': None,
                  'arm_model': chosen, 'parameter_errors': dict(result.param_errors),
                  'fit_bounds': {'estimates': bounds.to_record(), 'parameters': dict(result.fit_bounds)},
                  'parameter_correlations': dict(result.param_correlations),
                  'automatic_refinement': {
                      'method': 'pyFAI SingleGeometry.extract_cp seeded by a stacked calibration',
                      'extraction_seed': 'numpy global generator seeded by frame index, restored after',
                      'invalid_pixels': 'the detector invalid-pixel value 4294967295 (uint32 maximum) is left out '
                                        'whatever the threshold',
                      'seed_sha256': digest, 'source': source, 'calibrant': str(calibrant),
                      'points_per_degree': float(points_per_degree), 'max_counts': max_counts,
                      'mask_sha256': None if mask is None else hashlib.sha256(repr(np.shape(mask)).encode()
                          + np.packbits(np.asarray(mask, dtype=bool)).tobytes()).hexdigest(),
                      'frame_screen': frame_screen.to_provenance(), 'excluded_frames': list(points.excluded),
                      'outlier_threshold_sigma': reject_outliers, 'rejected_points': result.rejected_points,
                      'validation': validation}}
    if points.screening_bypassed_labels:
        provenance['automatic_refinement']['frame_screen'].update(
            positive_total_screening=False,
            positive_total_screening_bypassed_labels=list(points.screening_bypassed_labels))
    if conditioning is not None and conditioning.mode != 'off':
        provenance['automatic_refinement']['conditioning'] = conditioning.to_dict()
    if points.bad_pixel_policy is not None:
        provenance['automatic_refinement']['bad_pixels'] = {**points.bad_pixel_policy.record(),
                                                            'pixels': [list(pixel) for pixel in points.bad_pixels]}
    if instrument_geometry is not None:  # which motor drives which circle, as the guided fit records it
        provenance['instrument_geometry'] = dict(instrument_geometry)
    if energy:
        provenance['energy_refinement'] = energy
    provenance = json.loads(json.dumps(provenance, default=float))
    message = ('Automatic refinement: detector mount and sample offset refined'
               if chosen == 'stacked_extended' else f'Automatic refinement: five-parameter arm kept ({reason})')
    message += bound_contact_note(result.fit_bounds)
    if energy:
        message += (f"; energy {energy['refined_eV']:.1f} ± {energy['sigma_eV']:.1f} eV (recorded "
                    f"{energy['recorded_eV']:.1f}" + (f", held at ±{energy['bound_eV']:g} eV)"
                                                       if energy['at_bound'] else ")"))
    return CalibrationFit('multigeometry', {'calibration': asset, 'provenance': provenance},
                          result.rms_q, result.condition_number, result.n_points, message,
                          point_residuals=fit_point_residuals(result, controls,
                                                              [frame['index'] for frame in points.frames]))


__all__ = ['ScanRingPoints', 'extract_scan_ring_points', 'refine_arm_from_scan',
           'stratified_frame_indices']
