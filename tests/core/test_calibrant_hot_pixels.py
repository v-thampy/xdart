"""CALIBRATION-HOT-PIXELS-1229: the calibration window's automatic refinement and calibrant preview leave out the
calibrant scan's hot and dead pixels, as Stitch does (HOT-PIXEL-MASK-1229's rule, found once from the scan's first
Unchanged frames), and record which (the maintainer, 2026-12-05: "Preview and refinement"). Without a policy each
keeps its earlier path."""
from dataclasses import replace

import numpy as np

from tests.core.test_calibrant_preview import refined_scan  # noqa: F401  (a fixture)
from tests.core.test_stitch_autocalibration import ROW_ANGLES, five_parameter_seed, ring_scan

STUCK = 945681  # a stuck pixel's reading in every frame, empty exposures included
SMALL = dict(npt_rad=80, npt_azim=36, npt_1d=120)


def _policy():
    from xrd_tools.corrections.hot_pixels import BadPixelPolicy, DEFAULT_HOT_PIXEL_CUTOFF
    return BadPixelPolicy(DEFAULT_HOT_PIXEL_CUTOFF, dead=True)  # Stitch's defaults


def _stick(root, count=28, seed=0):
    """Write ``STUCK`` into ``count`` pixels of every frame of ``root``'s ring scan: none in the detector's gaps and none
    beside another, so each is isolated from the first two frames. Returns their mask."""
    from pyFAI.detectors import detector_factory
    gaps = np.asarray(detector_factory('Pilatus300kw').calc_mask(), dtype=bool)
    rng = np.random.default_rng(seed)
    stuck = np.zeros(gaps.shape, bool)
    while np.count_nonzero(stuck) < count:
        row, col = (int(value) for value in rng.integers((0, 0), gaps.shape))
        if not gaps[row, col] and not stuck[max(row - 1, 0):row + 2, max(col - 1, 0):col + 2].any():
            stuck[row, col] = True
    for path in (root / 'images').glob('*.raw'):
        image = np.fromfile(path, dtype='<i4').reshape(gaps.shape)
        image[stuck] = STUCK
        image.tofile(path)
    return stuck


def _controls(points):
    return ([frame['points'] for frame in points.frames],
            [(control.row_positions.tolist(), control.col_positions.tolist(), control.rings.tolist())
             for control in points.controls])


def test_the_ring_search_and_frame_screen_leave_out_the_scans_hot_pixels(tmp_path):
    from xrd_tools.integrate.stitch_autocalibration import extract_scan_ring_points
    spec = ring_scan(tmp_path / 'scan')
    stuck = _stick(tmp_path / 'scan')
    seed = five_parameter_seed(ROW_ANGLES)
    masked = extract_scan_ring_points(spec, seed, max_frames=12, mask=stuck)
    left_in = extract_scan_ring_points(spec, seed, max_frames=12)
    assert _controls(left_in) != _controls(masked)  # the stuck pixels reach the ring search unless left out
    found = extract_scan_ring_points(spec, seed, max_frames=12, bad_pixels=_policy())
    assert _controls(found) == _controls(masked)
    assert found.bad_pixels == tuple((int(row), int(col)) for row, col in np.argwhere(stuck))
    assert left_in.bad_pixels == () and masked.bad_pixels == ()


def test_the_refinement_records_the_pixels_it_left_out_beside_the_mask_files_record(tmp_path):
    from xrd_tools.corrections.hot_pixels import HOT_PIXEL_RULE
    from xrd_tools.integrate.stitch_autocalibration import refine_arm_from_scan
    spec = ring_scan(tmp_path / 'scan')
    stuck = _stick(tmp_path / 'scan')
    seed = five_parameter_seed(ROW_ANGLES)
    masked = refine_arm_from_scan(spec, seed, max_frames=12, mask=stuck)
    fit = refine_arm_from_scan(spec, seed, max_frames=12, bad_pixels=_policy())
    assert fit.asset['calibration'] == masked.asset['calibration']
    assert (fit.rms_q, fit.n_points) == (masked.rms_q, masked.n_points)
    automatic = fit.asset['provenance']['automatic_refinement']
    assert automatic['bad_pixels'] == {'rule': HOT_PIXEL_RULE, 'hot_cutoff': 100.0, 'dead_pixels': True,
                                       'unchanged_frames': 10, 'pixels': np.argwhere(stuck).tolist()}
    assert automatic['mask_sha256'] is None  # no mask file: its record is not the found pixels'
    assert 'bad_pixels' not in masked.asset['provenance']['automatic_refinement']


def test_the_preview_leaves_out_the_scans_hot_pixels_found_in_the_fitted_camera_frame(refined_scan):  # noqa: F811
    from xrd_tools.integrate.stitch_calibration import stitch_calibrant_preview
    spec, fit = refined_scan
    stuck = _stick(spec.uri.parent)
    plain = stitch_calibrant_preview(fit, spec, **SMALL)
    masked = stitch_calibrant_preview(fit, spec, mask=stuck, **SMALL)
    assert not np.array_equal(plain.profile[0].intensity, masked.profile[0].intensity, equal_nan=True)
    found = stitch_calibrant_preview(fit, spec, bad_pixels=_policy(), **SMALL)
    np.testing.assert_array_equal(found.payload.intensity, masked.payload.intensity)
    np.testing.assert_array_equal(found.profile[0].intensity, masked.profile[0].intensity)
    record = found.provenance['calibrant_preview']['bad_pixels']
    assert record['pixels'] == np.argwhere(stuck).tolist()
    assert 'bad_pixels' not in plain.provenance['calibrant_preview']
    # A camera turned by half: the frames are turned once, so the same pixels are found in the same place.
    for path in spec.uri.parent.joinpath('images').glob('*.raw'):
        np.rot90(np.fromfile(path, dtype='<i4').reshape(195, 1475), 2).tofile(path)
    turned = replace(fit, asset={**fit.asset, 'provenance': {**fit.asset['provenance'], 'image_rotation': 180}})
    again = stitch_calibrant_preview(turned, spec, bad_pixels=_policy(), **SMALL)
    assert again.provenance['calibrant_preview']['bad_pixels'] == record
    np.testing.assert_array_equal(again.payload.intensity, found.payload.intensity)
