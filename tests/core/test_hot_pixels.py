"""HOT-PIXEL-MASK-1229: one scan's hot pixels (``xrd_tools.corrections.hot_pixels``), the owner RSM, Stitch and
the direct-beam check share. The maintainer's rule: a pixel above the cutoff and ten times brighter than every
neighbour in at least 90 % of a scan's frames; RSM's exact rule (unchanged and above the cutoff in every frame) stays."""
import numpy as np
import pytest

from xrd_tools.corrections.hot_pixels import HotPixelEvidence, hot_pixel_mask


def scan(count, *, level=20., shape=(9, 12), seed=0):
    rng = np.random.default_rng(seed)
    return [rng.poisson(level, shape).astype(float) for _ in range(count)]


def test_a_pixel_isolated_in_90_percent_of_frames_is_masked_and_one_in_85_percent_is_not():
    frames = scan(20)
    for index, frame in enumerate(frames):
        frame[4, 5] = 5000. + 7 * index  # stuck high but never twice the same: today's exact rule misses it
        if index < 18:
            frame[2, 2] = 900.  # 18 of 20 frames
        if index < 17:
            frame[6, 9] = 900.  # 17 of 20 frames
    assert np.argwhere(hot_pixel_mask(frames, 100.)).tolist() == [[2, 2], [4, 5]]


def test_a_bright_feature_and_a_dim_isolated_pixel_are_kept():
    frames = scan(10, level=2.)
    for index, frame in enumerate(frames):
        frame[3:6, 3:6] = 2000. + index  # every pixel has an equally bright neighbour
        frame[7, 1] = 90.  # ten times its neighbours but under the cutoff
    assert not hot_pixel_mask(frames, 100.).any()


def test_the_exact_rule_stays_and_an_invalid_neighbour_is_skipped():
    frames = scan(6)
    for index, frame in enumerate(frames):
        frame[5, 5], frame[5, 6] = 300., 290. + index  # unchanged but not isolated: the exact rule masks it
        frame[0, 11], frame[1, 10] = 500. + index, np.nan  # a corner pixel beside an invalid one
    assert np.argwhere(hot_pixel_mask(frames, 100.)).tolist() == [[0, 11], [5, 5]]
    assert np.argwhere(hot_pixel_mask(frames, 100., exact=False)).tolist() == [[0, 11]]  # the direct-beam check's


def test_the_mask_builds_up_frame_by_frame_from_two_frames():
    frames = scan(8)
    for index, frame in enumerate(frames):
        if index not in (2, 3):
            frame[1, 1] = 800.  # isolated in 6 of 8: in 90 % of frames until the third
    evidence = HotPixelEvidence(100.)
    seen = []
    for count, frame in enumerate(frames, 1):
        evidence.add(frame)
        mask = evidence.mask()
        assert (mask is None) == (count < 2) == (hot_pixel_mask(frames[:count], 100.) is None)
        if mask is not None:
            assert np.array_equal(mask, hot_pixel_mask(frames[:count], 100.))
            seen.append(bool(mask[1, 1]))
    assert seen == [True, False, False, False, False, False, False]


@pytest.mark.parametrize('cutoff', [0., -1., float('nan'), float('inf')])
def test_a_cutoff_must_be_finite_and_positive(cutoff):
    with pytest.raises(ValueError, match='finite and positive'):
        HotPixelEvidence(cutoff)
