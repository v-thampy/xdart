"""HOT-PIXEL-MASK-1229: one scan's hot and dead pixels (``xrd_tools.corrections.hot_pixels``), the owner RSM, Stitch
and the direct-beam check share. The maintainer's rule: a pixel above the cutoff and ten times brighter than every
neighbour in at least 90 % of a scan's frames. RSM's exact rule (unchanged and above the cutoff in every frame) stays
once a scan has the Unchanged frames (10 by default, at least 5; fewer repeat a value by chance), and a dead pixel (0 in all of
them while each neighbour totals at least 20 counts) is masked from as many. RSM and Stitch find a scan's pixels once,
from its first Unchanged frames (the maintainer, 2026-12-04)."""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from xrd_tools.corrections.hot_pixels import (
    BadPixelPolicy, DEFAULT_UNCHANGED_FRAMES, HOT_PIXEL_RULE, MIN_UNCHANGED_FRAMES, HotPixelEvidence, hot_pixel_mask,
)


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


def test_the_exact_rule_joins_at_ten_frames_and_an_invalid_neighbour_is_skipped():
    frames = scan(11)
    for index, frame in enumerate(frames):
        frame[5, 5], frame[5, 6] = 300., 290. + index  # unchanged but not isolated: only the exact rule masks it
        frame[0, 11], frame[1, 10] = 500. + index, np.nan  # a corner pixel beside an invalid one
    evidence = HotPixelEvidence(100.)
    for count, frame in enumerate(frames, 1):
        evidence.add(frame)
        if count > 1:
            expected = [[0, 11], [5, 5]] if count >= 10 else [[0, 11]]
            assert np.argwhere(evidence.mask()).tolist() == expected, count
    assert np.argwhere(hot_pixel_mask(frames, 100., exact=False)).tolist() == [[0, 11]]  # the direct-beam check's


def test_a_short_scan_masks_no_pixel_for_repeating_its_value():
    """Real bright Stitch scans repeat 2,500-6,600 pixels' values in two frames, 0 or 1 in five and none in ten
    (1229/logs/short-scan-exact.txt): a value seen unchanged in fewer than ten frames is not a stuck pixel."""
    frame = scan(1, level=400.)[0]  # every pixel above the cutoff
    for count in (2, 9):
        assert not hot_pixel_mask([frame] * count, 100.).any()
    assert hot_pixel_mask([frame] * 10, 100.).all()
    assert hot_pixel_mask([frame] * 5, 100., unchanged_frames=5).all()  # the Unchanged frames, as typed
    assert not hot_pixel_mask([frame] * 4, 100., unchanged_frames=5).any()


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


def _dead_scan(count, level, *, shape=(7, 8)):
    """Frames at ``level`` counts a pixel with pixel (3, 4) dead at 0."""
    frames = [np.full(shape, float(level)) for _ in range(count)]
    for frame in frames:
        frame[3, 4] = 0.
    return frames


def test_a_dead_pixel_is_masked_once_its_neighbours_total_twenty_counts_in_the_unchanged_frames():
    """0 in every frame while each neighbour totals at least 20 counts (2 counts in each of 10 frames); with 19 it is a
    dim pixel that may count nothing, and with fewer than the Unchanged frames nothing is known (the maintainer's pick,
    2026-12-04: real STO frames hold 1,352 such zeros beside merely non-zero neighbours, none from 5 counts)."""
    evidence = HotPixelEvidence(None, dead=True)
    for count, frame in enumerate(_dead_scan(10, 2.), 1):
        evidence.add(frame)
        assert evidence.complete is (count == DEFAULT_UNCHANGED_FRAMES)
        if count > 1:
            assert np.argwhere(evidence.mask()).tolist() == ([[3, 4]] if count == 10 else []), count
    dim = _dead_scan(10, 2.)
    dim[0][2, 5] = 1.  # one neighbour totals 19
    assert not hot_pixel_mask(dim, None, dead=True).any()
    assert np.argwhere(hot_pixel_mask(_dead_scan(5, 4.), None, dead=True, unchanged_frames=5)).tolist() == [[3, 4]]
    assert not hot_pixel_mask(_dead_scan(10, 2.), 100.).any()  # dead pixels only when asked for


def test_a_neighbour_under_the_floor_counts_nothing():
    """A neighbour's values under the floor (a signed detector's -1, a float frame below 0) count nothing, as an invalid
    one's do: -3 in each of 10 frames totals 0, so the zero beside it is kept. A grouped Difference point's signed values
    never reach the dead test (``BadPixelPolicy.for_points``)."""
    assert not hot_pixel_mask(_dead_scan(10, -3.), None, dead=True).any()


def test_a_scan_of_difference_points_looks_for_hot_pixels_only():
    """A Difference point is Image 2 - Image 1: a working pixel reading the same in both images reads 0 there, as a dead
    one does, so a scan of them finds no dead pixels (the maintainer, 2026-12-04: "Skip for Difference")."""
    from xrd_tools.sources.point_images import PointImagePolicy

    policy = BadPixelPolicy(100., True, 5)
    for points in (None, PointImagePolicy(2, "average"), PointImagePolicy(2, "select", 2)):
        assert policy.for_points(points) == policy
    assert policy.for_points(PointImagePolicy(2, "difference")) == BadPixelPolicy(100., False, 5)
    assert not BadPixelPolicy(None, True, 5).for_points(PointImagePolicy(2, "difference")).active


def test_a_dead_pixel_reads_the_offset_and_an_invalid_neighbour_keeps_it():
    """RSM adds its Offset first, and a point's averaged images carry it with rounding: a dead pixel reads the Offset
    within rounding. A neighbour invalid in every frame (a module gap) counts nothing, so the pixel beside it is kept."""
    offset = 1e-6
    frames = [frame + offset for frame in _dead_scan(10, 3.)]
    for frame in frames:
        frame[3, 4] = (offset + offset + offset) / 3  # 1.0000000000000002e-06
        frame[0, 0] = 0.  # a corner pixel beside a gap
        frame[:, 1] = np.nan
    assert np.argwhere(hot_pixel_mask(frames, None, dead=True, floor=offset)).tolist() == [[3, 4]]
    assert not hot_pixel_mask(frames, None, dead=True).any()  # at a floor of 0, an Offset is a count


def test_an_infinite_value_is_invalid_as_nan_is():
    """Codex review 1, finding 5: a floating source's +inf is an invalid pixel, as NaN is, in each of the three tests:
    never hot or dead, and no one's neighbour."""
    def scan(edit):
        frames = []
        for index in range(5):
            frame = np.full((8, 10), 30. + index)
            edit(frame, index)
            frames.append(frame)
        return np.argwhere(hot_pixel_mask(frames, 100., dead=True, unchanged_frames=5)).tolist()

    def isolated(frame, index):  # stuck high with counts that vary (never unchanged), beside +inf
        frame[2, 2], frame[2, 3] = 500. + index, np.inf

    def unchanged(frame, _index):  # +inf throughout: unchanged and above the cutoff
        frame[5, 5] = np.inf

    def dead(frame, _index):  # 0 beside +inf, which counts nothing
        frame[4, 7], frame[4, 8] = 0., np.inf

    assert scan(isolated) == [[2, 2]]
    assert scan(unchanged) == []
    assert scan(dead) == []


@pytest.mark.parametrize("gap", (4294967295., -1., np.nan))
def test_the_pixels_a_run_leaves_out_are_no_ones_neighbour(gap):
    """What the Run leaves out (a calibrated detector's gaps, ``invalid``) is invalid as NaN is, whatever it reads: an
    Eiger's gaps read 4294967295 (``test_data/eiger``), a PILATUS's -1, and Auto leaves either out (NaN). Column 3 is
    a gap: none of it is hot (4294967295 is unchanged above the cutoff), (2, 2), stuck high with counts that vary beside
    it, is, and (4, 2), reading 0 beside it, is kept (a neighbour invalid in every frame counts nothing)."""
    gaps = np.zeros((8, 10), dtype=bool)
    gaps[:, 3] = True
    frames = []
    for index in range(5):
        frame = np.full((8, 10), 30. + index)
        frame[:, 3] = gap
        frame[2, 2], frame[4, 2] = 500. + index, 0.
        frames.append(frame)
    found = hot_pixel_mask(frames, 100., dead=True, unchanged_frames=5, invalid=gaps)
    assert np.argwhere(found).tolist() == [[2, 2]]
    assert BadPixelPolicy(100., True, 5).evidence(invalid=gaps).invalid is gaps


def test_a_policy_names_what_a_run_masks():
    policy = BadPixelPolicy(100, True, 12)
    assert (policy.hot_cutoff, policy.dead, policy.unchanged_frames, policy.active) == (100., True, 12, True)
    assert policy.identity() == (HOT_PIXEL_RULE, 100., True, 12)
    assert policy.record() == {"rule": HOT_PIXEL_RULE, "hot_cutoff": 100., "dead_pixels": True, "unchanged_frames": 12}
    assert BadPixelPolicy().active is False and BadPixelPolicy(dead=True).active is True
    assert BadPixelPolicy().unchanged_frames == DEFAULT_UNCHANGED_FRAMES == 10
    with pytest.raises(FrozenInstanceError):
        policy.dead = False
    evidence = BadPixelPolicy(None, True, 5).evidence(floor=2.)
    assert (evidence.cutoff, evidence.dead, evidence.unchanged_frames, evidence.floor) == (None, True, 5, 2.)
    assert MIN_UNCHANGED_FRAMES == 5  # the maintainer, 2026-12-04: "the minimum should be [5]"
    for bad, message in (({"unchanged_frames": 4}, "at least 5"), ({"unchanged_frames": True}, "whole number"),
                         ({"unchanged_frames": 2.5}, "whole number"), ({"hot_cutoff": 0.}, "finite and positive"),
                         ({"hot_cutoff": True}, "finite and positive"), ({"dead": 1}, "on or off")):
        with pytest.raises(ValueError, match=message):
            BadPixelPolicy(**bad)
    with pytest.raises(ValueError, match="hot or dead"):
        HotPixelEvidence(None)
