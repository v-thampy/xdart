"""HOT-PIXEL-MASK-1229, Stitch: each scan's hot and dead pixels (``xrd_tools.corrections.hot_pixels``, the owner RSM
and the direct-beam check share) are found once from its first Unchanged frames and left out of a native Stitch on
both backends exactly as an invalid pixel is. The saved result names them on each frame record, and a saved frame's
one-frame view leaves them out too. Mask hot pixels is the form's ``hot_pixel_cutoff``, Mask dead pixels its
``dead_pixels`` and Unchanged frames its ``unchanged_frames``; off keeps the identity a form and its plan had before."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from tests.core.test_stitch_operation import _native_form
from xrd_tools.analysis.module_transaction import ModuleDisposition
from xrd_tools.analysis.stitch_operation import read_stitch_contributor_view, run_stitch_operation
from xrd_tools.analysis.stitch_values import prepare_stitch_tool
from xrd_tools.corrections.hot_pixels import HOT_PIXEL_RULE
from xrd_tools.integrate.stitch_conditioning import StitchConditioning

_STUCK = (60, 100)  # row, column: off the synthetic ring, in both backends' frames
_INVALID = StitchConditioning("manual", None, 40_000.)  # a ceiling between a 50,000-count pixel and every other pixel


def _stuck(frame, index):
    frame[_STUCK] = 50_000 + 7 * index  # never twice the same value: the exact rule alone misses it


def _edited_form(root, backend, edit=_stuck, *, scans="1", extra=0, **changes):
    """The synthetic native scans with ``edit(frame, index)`` applied to scan 1's frames (scan 2 keeps the frames it
    had); ``extra`` adds that many frames to scan 1, copies of its second at the same pose."""
    root.mkdir()
    form = _native_form(root, backend, scans=scans)
    images = Path(form.image_dir)
    if extra:
        spec = Path(form.spec_path)
        head, tail = spec.read_text().split("#S 2", 1)
        lines = head.rstrip("\n").split("\n")
        spec.write_text("\n".join((*lines, *[lines[-1]] * extra)) + "\n\n#S 2" + tail, encoding="utf-8",
                        newline="\n")
        for index in range(2, 2 + extra):
            (images / f"sample_scan1_{index:04d}.raw").write_bytes((images / "sample_scan1_0001.raw").read_bytes())
    for index, path in enumerate(sorted(images.glob("sample_scan1_*.raw"))):
        frame = np.fromfile(path, dtype=np.int32).reshape(form.detector_shape)
        edit(frame, index)
        frame.tofile(path)
    return replace(form, **changes)


def _stitched(form):
    request, = prepare_stitch_tool(form).requests
    result = run_stitch_operation(request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    return result


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_stuck_pixel_is_left_out_of_stitch_as_an_invalid_pixel_is(tmp_path, backend):
    masked = _stitched(_edited_form(tmp_path / "masked", backend, hot_pixel_cutoff=100.))
    # the same frames with the pixel made invalid instead
    invalid = _stitched(_edited_form(tmp_path / "invalid", backend, conditioning=_INVALID))
    plain = _stitched(_edited_form(tmp_path / "plain", backend))
    np.testing.assert_array_equal(masked.payload.intensity, invalid.payload.intensity)
    assert not np.allclose(masked.payload.intensity, plain.payload.intensity, equal_nan=True)  # the pixel counts
    assert masked.bad_pixels == ((_STUCK[1], _STUCK[0]),) and invalid.bad_pixels == plain.bad_pixels == ()
    plan = masked.request.provenance["plan"]
    assert plan["bad_pixels"] == {"rule": HOT_PIXEL_RULE, "hot_cutoff": 100., "dead_pixels": False,
                                  "unchanged_frames": 10}
    assert "bad_pixels" not in plain.request.provenance["plan"]
    assert masked.request.module.plan_fingerprint != plain.request.module.plan_fingerprint
    assert [row.get("bad_pixels") for row in masked.payload.contributing_frames] == [[list(_STUCK)]] * 2
    assert all("bad_pixels" not in row for row in invalid.payload.contributing_frames)


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_dead_pixel_is_left_out_of_stitch_as_an_invalid_pixel_is(tmp_path, backend):
    """A pixel reading 0 in all five frames while each neighbour totals 75 counts: Mask dead pixels alone (no hot-pixel
    cutoff) leaves it out once the scan has its Unchanged frames (5 here), as a pixel made invalid is left out."""
    def edited(level):
        def edit(frame, _index):
            row, column = _STUCK
            frame[row - 1:row + 2, column - 1:column + 2] = 15
            frame[_STUCK] = level
        return edit

    masked = _stitched(_edited_form(tmp_path / "masked", backend, edited(0), extra=3, dead_pixels=True,
                                    unchanged_frames=5))
    invalid = _stitched(_edited_form(tmp_path / "invalid", backend, edited(50_000), extra=3, conditioning=_INVALID))
    plain = _stitched(_edited_form(tmp_path / "plain", backend, edited(0), extra=3))
    np.testing.assert_array_equal(masked.payload.intensity, invalid.payload.intensity)
    assert not np.allclose(masked.payload.intensity, plain.payload.intensity, equal_nan=True)
    assert masked.bad_pixels == ((_STUCK[1], _STUCK[0]),)
    assert masked.request.provenance["plan"]["bad_pixels"] == {
        "rule": HOT_PIXEL_RULE, "hot_cutoff": None, "dead_pixels": True, "unchanged_frames": 5}
    # with the default ten Unchanged frames, five frames cannot tell a dead pixel from a dim one
    assert _stitched(_edited_form(tmp_path / "short", backend, edited(0), extra=3, dead_pixels=True)).bad_pixels == ()


def test_a_scans_pixels_are_found_from_its_first_unchanged_frames_only(tmp_path):
    """Scan 1 has six frames, the pixel stuck high in the first five: found from those five, it is masked in all six
    frames; found from all six, it is hot in five of six, under 90 %, and is kept."""
    def first_five(frame, index):
        # frames 2 to 5 copy frame 1, and the ring's Poisson noise repeats 1,646 values above the cutoff between frames
        # 0 and 1, which the exact rule would mask; a shift beyond the frames' 509 counts repeats none, so only the
        # stuck pixel is found
        frame += 1000 * index
        if index < 5:
            _stuck(frame, index)

    found = _stitched(_edited_form(tmp_path / "five", "multigeometry", first_five, extra=4,
                                   hot_pixel_cutoff=100., unchanged_frames=5))
    assert [row.get("bad_pixels") for row in found.payload.contributing_frames] == [[list(_STUCK)]] * 6
    kept = _stitched(_edited_form(tmp_path / "six", "multigeometry", first_five, extra=4,
                                  hot_pixel_cutoff=100., unchanged_frames=6))
    assert len(kept.payload.contributing_frames) == 6 and kept.bad_pixels == ()


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_saved_frames_one_frame_view_leaves_its_hot_pixels_out(tmp_path, backend):
    """The saved 2-D result's frame records name the pixel; its one-frame view reduces the frame without it, as a
    pixel made invalid is reduced, and shows it blank in the raw frame."""
    def stitched(name, **changes):
        form = _edited_form(tmp_path / name, backend, mode="2d", **changes)
        return _stitched(replace(form, output_path=Path(form.output_path).with_name("sample_stitch2d.nexus")))
    masked = stitched("masked", hot_pixel_cutoff=100.)
    invalid = stitched("invalid", conditioning=_INVALID)
    plain = stitched("plain")
    for row in masked.payload.contributing_frames:
        scan, frame = row["key"].split("/")
        views = [read_stitch_contributor_view(result.payload, int(frame[6:]), scan=scan[5:])
                 for result in (masked, invalid, plain)]
        np.testing.assert_array_equal(views[0].intensity_2d, views[1].intensity_2d)
        assert not np.allclose(views[0].intensity_2d, views[2].intensity_2d, equal_nan=True)
        expected = np.array(views[2].raw, dtype=float)
        expected[_STUCK] = np.nan
        np.testing.assert_array_equal(views[0].raw, expected)


@pytest.mark.parametrize(("backend", "turn", "pixel"), (
    ("multigeometry", {"image_rotation": 180, "image_flip": True}, [134, 100]),
    ("xu_hist", {}, list(_STUCK)),  # xu_hist takes no turn
))
def test_a_grouped_scan_is_masked_named_and_viewed_as_its_frames_are(tmp_path, backend, turn, pixel):
    """Codex review 1, finding 2: scan 1 grouped two images a point, each point's two images the same frame, is
    stitched, masked, named and viewed as its frames are ungrouped. MultiGeometry turns both 180° and mirrors them,
    which puts the stuck raw pixel (60, 100) at (134, 100); a grouped saved frame's one-frame view reads on both."""
    from xrd_tools.sources.point_images import PointImagePolicy

    def stitched(name, grouped):
        form = _edited_form(tmp_path / name, backend, mode="2d", hot_pixel_cutoff=100., **turn)
        if grouped:
            images = Path(form.image_dir)
            frames = [path.read_bytes() for path in sorted(images.glob("sample_scan1_*.raw"))]
            for index, data in enumerate(frame for frame in frames for _ in range(2)):
                (images / f"sample_scan1_{index:04d}.raw").write_bytes(data)
            form = replace(form, source_selection=replace(form.source_selection, point_image_choices=(
                (form.spec_path, "1.1", PointImagePolicy(2, "average")),)))
        return _stitched(replace(form, output_path=Path(form.output_path).with_name("sample_stitch2d.nexus")))

    plain, grouped = stitched("plain", False), stitched("grouped", True)
    for result in (plain, grouped):
        assert [row.get("bad_pixels") for row in result.payload.contributing_frames] == [[pixel]] * 2
    np.testing.assert_allclose(grouped.payload.intensity, plain.payload.intensity, rtol=1e-12, equal_nan=True)
    for row in plain.payload.contributing_frames:
        scan, frame = row["key"].split("/")
        mine, theirs = (read_stitch_contributor_view(result.payload, int(frame[6:]), scan=scan[5:])
                        for result in (grouped, plain))
        np.testing.assert_allclose(mine.intensity_2d, theirs.intensity_2d, rtol=1e-12, equal_nan=True)
        assert np.isnan(theirs.raw[tuple(pixel)])
        np.testing.assert_array_equal(mine.raw, theirs.raw)


@pytest.mark.parametrize(("cutoff", "masked"), ((100., ((_STUCK[1], _STUCK[0]),)), (None, ())))
@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_difference_scans_hot_pixels_are_masked_and_its_zeros_kept(tmp_path, backend, cutoff, masked):
    """A Difference point is Image 2 - Image 1, so a working pixel reading the same in both images reads 0 there as a
    dead one does: Stitch masks a Difference scan's hot pixels, not its zeros (the maintainer, 2026-12-04: "Skip for
    Difference"), and with Mask hot pixels off it looks for nothing. Five points, each Image 2 its Image 1 plus a lit
    frame in which (60, 100) is stuck high and (70, 300) reads 0."""
    from xrd_tools.sources.point_images import PointImagePolicy

    form = _edited_form(tmp_path / "difference", backend, lambda _frame, _index: None, extra=3,
                        hot_pixel_cutoff=cutoff, dead_pixels=True, unchanged_frames=5)
    images = Path(form.image_dir)
    frames = [np.fromfile(path, dtype=np.int32).reshape(form.detector_shape)
              for path in sorted(images.glob("sample_scan1_*.raw"))]
    for index, first in enumerate(frames):
        lit = np.full(form.detector_shape, 10 + index, dtype=np.int32)
        lit[70, 300], lit[_STUCK] = 0, 50_000
        first.tofile(images / f"sample_scan1_{2 * index:04d}.raw")
        (first + lit).tofile(images / f"sample_scan1_{2 * index + 1:04d}.raw")
    result = _stitched(replace(form, source_selection=replace(form.source_selection, point_image_choices=(
        (form.spec_path, "1.1", PointImagePolicy(2, "difference")),))))
    assert result.bad_pixels == masked


@pytest.mark.parametrize("mode", ("auto", "off"))
def test_a_calibrated_detector_gap_is_no_ones_neighbour(tmp_path, monkeypatch, mode):
    """Codex review 1, finding 5: the calibrated detector's gaps are invalid in the mask evidence as in the science,
    whatever they read: an Eiger's read 4294967295 (``test_data/eiger``), which Auto leaves out and Off keeps. Row 61
    is a gap: none of it is hot (it is unchanged above the cutoff, and its pixels would be on every frame's record),
    (60, 100), stuck high with counts that vary beside it, is, and (62, 300), reading 0 beside it, is kept."""
    from xrd_tools.analysis import stitch_operation

    gaps = np.zeros((195, 487), dtype=bool)
    gaps[61] = True
    gaps.setflags(write=False)
    monkeypatch.setattr(stitch_operation, "_detector_mask", lambda _diffractometer: gaps)
    form = _edited_form(tmp_path / mode, "multigeometry", lambda _frame, _index: None, extra=3, raw_dtype="uint32",
                        conditioning=StitchConditioning(mode), hot_pixel_cutoff=100., dead_pixels=True,
                        unchanged_frames=5)
    for index, path in enumerate(sorted(Path(form.image_dir).glob("sample_scan1_*.raw"))):
        frame = np.full(form.detector_shape, 20 + index, dtype=np.uint32)
        frame[61], frame[_STUCK], frame[62, 300] = 4294967295, 50_000 + 7 * index, 0
        frame.tofile(path)
    assert _stitched(form).bad_pixels == ((_STUCK[1], _STUCK[0]),)


def test_a_saved_plan_names_a_masking_rule_the_owner_takes():
    """A saved Stitch plan's record is checked without the owner (and numpy), from 5 Unchanged frames as the owner."""
    from xrd_tools.analysis.module_transaction import _bad_pixels_record
    from xrd_tools.corrections.hot_pixels import BadPixelPolicy

    record = BadPixelPolicy(100., True, 5).record()
    assert _bad_pixels_record(record) and not _bad_pixels_record({**record, "unchanged_frames": 4})


def test_each_scan_masks_its_own_hot_pixels(tmp_path):
    """Scan 2 is scan 1's frames without the stuck pixel: only scan 1's frames are masked."""
    result = _stitched(_edited_form(tmp_path / "group", "multigeometry", scans="[1,2]", hot_pixel_cutoff=100.))
    assert [(row["key"].split("/")[0], row.get("bad_pixels")) for row in result.payload.contributing_frames] == [
        ("scan_1-1.1", [list(_STUCK)]), ("scan_1-1.1", [list(_STUCK)]), ("scan_2-2.1", None), ("scan_2-2.1", None)]


def test_a_notebook_keeps_the_masking_settings_and_an_older_one_restores_none(tmp_path):
    from xrd_tools.notebooks.operation_replay import _restore_forms, capture_stitch_form
    form = _native_form(tmp_path, "multigeometry", scans="1")
    names = ("hot_pixel_cutoff", "dead_pixels", "unchanged_frames")
    # {}: every field left out, as every notebook before 1.2.29 has it; a default Unchanged frames is left out too
    for changes in ({"hot_pixel_cutoff": 250., "dead_pixels": True, "unchanged_frames": 12}, {"dead_pixels": True}, {}):
        chosen = replace(form, **changes)
        configuration = json.loads(json.dumps(capture_stitch_form(chosen)))
        assert {name for name in names if f'"{name}"' in json.dumps(configuration)} == set(changes)
        restored, = _restore_forms("stitch", configuration, data_root=tmp_path, output_root=tmp_path)
        assert [getattr(restored, name) for name in names] == [getattr(chosen, name) for name in names]
        assert restored.fingerprint == chosen.fingerprint
