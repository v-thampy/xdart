"""HOT-PIXEL-MASK-1229, Stitch: each scan's hot and dead pixels (``xrd_tools.corrections.hot_pixels``, the owner RSM
and the direct-beam check share) are found once from its first Unchanged frames and left out of a native Stitch on
both backends exactly as an invalid pixel is. The saved result names each scan's once, and a saved frame's one-frame
view leaves them out too. Mask hot pixels is the form's ``hot_pixel_cutoff``, Mask dead pixels its
``dead_pixels`` and Unchanged frames its ``unchanged_frames``; off keeps the identity a form and its plan had before."""
from dataclasses import replace
import json
from pathlib import Path
import weakref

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


def _frame_pixels(result):
    """Each saved frame's hot and dead pixels as the result's readers take them (None: none)."""
    from xrd_tools.analysis.stitch_operation import _recorded_bad_pixels
    return [_recorded_bad_pixels(result.payload, row["identity"]["frame_index"],
                                 row["key"].split("/")[0][5:] if "/" in row["key"] else None)
            for row in result.payload.contributing_frames]


def _saved_frames(result):
    return json.loads(result.payload.inspection.frame_manifest_json)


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
    assert _frame_pixels(masked) == [[list(_STUCK)]] * 2 and _frame_pixels(invalid) == [None] * 2
    for result in (invalid, plain):  # with both masks off a result's frames are saved as before 1.2.29
        manifest = _saved_frames(result)
        assert set(manifest) == {"source_base", "records"}
        assert not any("bad_pixels" in row for row in manifest["records"])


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
    assert _frame_pixels(found) == [[list(_STUCK)]] * 6
    kept = _stitched(_edited_form(tmp_path / "six", "multigeometry", first_five, extra=4,
                                  hot_pixel_cutoff=100., unchanged_frames=6))
    assert len(kept.payload.contributing_frames) == 6 and kept.bad_pixels == ()


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_saved_frames_one_frame_view_leaves_its_hot_pixels_out(tmp_path, backend, monkeypatch):
    """The saved 2-D result's frame records name the pixel; its one-frame view reduces the frame without it, as a
    pixel made invalid is reduced, and shows it blank in the raw frame."""
    def stitched(name, **changes):
        form = _edited_form(tmp_path / name, backend, mode="2d", **changes)
        return _stitched(replace(form, output_path=Path(form.output_path).with_name("sample_stitch2d.nexus")))
    masked = stitched("masked", hot_pixel_cutoff=100.)
    invalid = stitched("invalid", conditioning=_INVALID)
    plain = stitched("plain")
    class DecodedManifest(dict):
        pass

    text = masked.payload.inspection.frame_manifest_json
    loads = json.loads
    decoded = []

    def track_manifest(value, *args, **kwargs):
        manifest = loads(value, *args, **kwargs)
        if value == text:
            assert all(receipt() is None for receipt in decoded)
            manifest = DecodedManifest(manifest)
            decoded.append(weakref.ref(manifest))
        return manifest

    monkeypatch.setattr(json, "loads", track_manifest)
    for row in masked.payload.contributing_frames:
        scan, frame = row["key"].split("/")
        views = [read_stitch_contributor_view(result.payload, int(frame[6:]), scan=scan[5:])
                 for result in (masked, invalid, plain)]
        np.testing.assert_array_equal(views[0].intensity_2d, views[1].intensity_2d)
        assert not np.allclose(views[0].intensity_2d, views[2].intensity_2d, equal_nan=True)
        expected = np.array(views[2].raw, dtype=float)
        expected[_STUCK] = np.nan
        np.testing.assert_array_equal(views[0].raw, expected)
    assert len(decoded) >= 2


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
        assert _frame_pixels(result) == [[pixel]] * 2
    np.testing.assert_allclose(grouped.payload.intensity, plain.payload.intensity, rtol=1e-12, equal_nan=True)
    for row in plain.payload.contributing_frames:
        scan, frame = row["key"].split("/")
        mine, theirs = (read_stitch_contributor_view(result.payload, int(frame[6:]), scan=scan[5:])
                        for result in (grouped, plain))
        np.testing.assert_allclose(mine.intensity_2d, theirs.intensity_2d, rtol=1e-12, equal_nan=True)
        assert np.isnan(theirs.raw[tuple(pixel)])
        np.testing.assert_array_equal(mine.raw, theirs.raw)


@pytest.mark.parametrize(("rotation", "flip"), ((90, False), (270, True), (180, True)))
def test_a_turned_grouped_points_signal_and_variance_are_turned_after_combining(rotation, flip):
    """Finding 2: the source that turns frames turns a grouped point's combined signal and its Poisson variance (the
    error model's) the same way, as it turns its one-image frames, whatever a quarter turn does to a non-square frame's
    shape (``_OrientedSource.load_point_frame`` turns after combining too)."""
    from xrd_tools.analysis.stitch_operation import _OrientedSource
    from xrd_tools.core.geometry.diffractometer import ImageOrientation
    from xrd_tools.core.scan import ScanFrame
    from xrd_tools.sources.memory import MemoryFrameSource
    from xrd_tools.sources.point_images import PointImagePolicy, combine_point_statistics

    planes = (np.arange(12.).reshape(3, 4), 3 * np.arange(12.).reshape(3, 4)[::-1])
    policy = PointImagePolicy(2, "average")

    def statistics(label=0, conditioning=None, saturation=None, *, poisson=False, native_transform=None):
        return combine_point_statistics(planes.__getitem__, range(2), policy, conditioning, saturation,
                                        poisson=poisson, native_transform=native_transform)

    frame = ScanFrame(index=0, image=planes[0])
    frame.point_statistics_loader = statistics
    orientation = ImageOrientation(rotation=rotation, flip_horizontal=flip)
    turned = _OrientedSource(MemoryFrameSource([frame]), orientation, 1 << 20).frame_for(0)
    found, plain = turned.point_statistics_loader(0, None, None, poisson=True), statistics(poisson=True)
    np.testing.assert_array_equal(found.signal, orientation.apply(plain.signal))
    np.testing.assert_array_equal(found.variance, orientation.apply(plain.variance))
    assert found.exposure_multiplier == plain.exposure_multiplier


def test_a_turned_stitch_of_two_grouped_scans_keeps_their_poisson_statistics(tmp_path):
    from xrd_tools.sources.point_images import PointImagePolicy

    def stitched(name, grouped):
        form = _edited_form(tmp_path / name, "multigeometry", scans="[1-2]", hot_pixel_cutoff=100.,
                            image_rotation=180, image_flip=True, error_model="poisson")
        if grouped:
            images = Path(form.image_dir)
            choices = []
            for scan in (1, 2):
                frames = [path.read_bytes() for path in sorted(images.glob(f"sample_scan{scan}_*.raw"))]
                for index, data in enumerate(frame for frame in frames for _ in range(2)):
                    (images / f"sample_scan{scan}_{index:04d}.raw").write_bytes(data)
                choices.append((form.spec_path, f"{scan}.1", PointImagePolicy(2, "average")))
            form = replace(form, source_selection=replace(form.source_selection, point_image_choices=tuple(choices)))
        return _stitched(form)

    plain, grouped = stitched("plain", False), stitched("grouped", True)
    assert grouped.bad_pixels == plain.bad_pixels == ((100, 134),)
    np.testing.assert_allclose(grouped.payload.intensity, plain.payload.intensity, rtol=1e-12, equal_nan=True)
    # Averaging two identical exposures halves the independently propagated variance.
    # Each saved sigma has already been rounded to the record's floating-point precision.
    tolerance = 2 * np.finfo(grouped.payload.sigma.dtype).eps
    np.testing.assert_allclose(grouped.payload.sigma, plain.payload.sigma / np.sqrt(2), rtol=tolerance,
                               equal_nan=True)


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


def _run(form):
    """A Run's result, and whether it integrated any frame (any "science" progress)."""
    request, = prepare_stitch_tool(form).requests
    stages = []
    result = run_stitch_operation(request, progress_callback=lambda progress: stages.append(progress.stage))
    return result, "science" in stages


def _three_stuck(frame, index):
    """Three stuck pixels off the ring; a shift beyond the frames' counts repeats no value, so nothing else is found."""
    frame += 1000 * index
    for pixel in (_STUCK, (20, 40), (170, 450)):
        frame[pixel] = 50_000 + 7 * index


@pytest.mark.parametrize("backend", ("multigeometry", "xu_hist"))
def test_a_scan_with_more_pixels_than_a_record_holds_is_refused_before_integrating(tmp_path, backend, monkeypatch):
    """Codex review 1, finding 3: a saved result holds at most 65,536 hot or dead pixels for one scan, so a scan with
    more is refused before any frame is integrated, not when the result is saved after all of them. 337 columns off
    MultiGeometry's synthetic ring (65,715 pixels) read 500 in every frame: unchanged above the cutoff, each is hot."""
    columns = np.r_[0:169, 319:487] if backend == "multigeometry" else np.r_[0:337]

    def edit(frame, _index):
        frame[:, columns] = 500

    unravel = np.unravel_index
    expanded = []

    def track_unravel(indices, *args, **kwargs):
        expanded.append(np.size(indices))
        return unravel(indices, *args, **kwargs)

    monkeypatch.setattr(np, "unravel_index", track_unravel)
    result, integrated = _run(_edited_form(tmp_path / "many", backend, edit, extra=3, hot_pixel_cutoff=100.,
                                           unchanged_frames=5))
    assert (result.terminal.disposition, result.terminal.code) == (ModuleDisposition.REFUSED, "BAD_PIXELS_TOO_MANY")
    assert "65,536" in result.terminal.diagnostic and not integrated
    assert max(expanded, default=0) <= 65_536


def test_a_scans_pixels_are_saved_once_however_many_frames_it_has(tmp_path, monkeypatch):
    """The maintainer, 2026-12-04 ("it removes the cap and its refusal"): a result saves each scan's hot and dead
    pixels once, so no count across its frames refuses a Run. Three stuck pixels on each of five frames are 15 entries,
    which the 1.2.29 candidate refused with its cap set to 14 (``_MAX_BAD_PIXEL_ENTRIES``, set here as it had it;
    nothing reads it now): the Run is saved, with the three pixels once."""
    from xrd_tools.io import analysis_stitch_auxiliary as auxiliary

    monkeypatch.setattr(auxiliary, "_MAX_BAD_PIXEL_ENTRIES", 14, raising=False)
    result, integrated = _run(_edited_form(tmp_path / "three", "multigeometry", _three_stuck, extra=3,
                                           hot_pixel_cutoff=100., unchanged_frames=5))
    assert (result.terminal.disposition, integrated) == (ModuleDisposition.COMMITTED, True), result.terminal
    three = [[20, 40], list(_STUCK), [170, 450]]
    assert list(_saved_frames(result).get("bad_pixels", {}).values()) == [three]
    assert _frame_pixels(result) == [three] * 5


def test_the_writer_refuses_a_scans_records_that_carry_different_pixels(tmp_path, monkeypatch):
    """A result saves a scan's hot and dead pixels once, so its writer refuses frame records of one scan (one source)
    that carry a different list, or none, rather than save one list for all of them."""
    from xrd_tools.io import analysis_stitch_auxiliary as auxiliary

    writer, saved = auxiliary.analysis_contributing_frames_manifest, []
    monkeypatch.setattr(auxiliary, "analysis_contributing_frames_manifest",
                        lambda records, **options: saved.append((records, options)) or writer(records, **options))
    _stitched(_edited_form(tmp_path / "one", "multigeometry", hot_pixel_cutoff=100.))
    (records, options), = saved
    *first, last = [dict(record) for record in records]
    assert last["bad_pixels"] == [list(_STUCK)]
    for edited in ({**last, "bad_pixels": [[1, 2]]}, {k: v for k, v in last.items() if k != "bad_pixels"},
                   {**last, "bad_pixels": None}, {**last, "bad_pixels": [[float(_STUCK[0]), _STUCK[1]]]}):
        with pytest.raises(ValueError, match="hot or dead pixels"):
            writer([*first, edited], **options)


@pytest.mark.parametrize("mutation", ("on-each-frame", "no-such-scan", "empty", "not-pairs"))
def test_a_saved_result_lists_each_scans_pixels_once_or_is_refused(tmp_path, mutation):
    """A saved result lists a scan's hot and dead pixels once, by the source of its frames. The reader refuses them
    listed on each frame record (the 1.2.29 candidate's layout, which never shipped), listed for no scan of the result,
    an empty list of scans, and a list that is not [row, column] pairs."""
    import h5py

    from xrd_tools.io.analysis_artifact import AnalysisArtifactInvalid, read_analysis_artifact
    from xrd_tools.io.analysis_stitch_auxiliary import canonical_frame_manifest

    result = _stitched(_edited_form(tmp_path / "one", "multigeometry", hot_pixel_cutoff=100.))
    path = result.payload.inspection.path
    read_analysis_artifact(path)  # as saved
    with h5py.File(path, "r+") as handle:
        found = []
        handle.visit(lambda name: found.append(name) if name.endswith("/contributing_frames_json") else None)
        name, = found
        manifest = json.loads(bytes(handle[name][()]))
        source = manifest["records"][0]["identity"]["source_id"]
        if mutation == "on-each-frame":
            pixels = manifest.pop("bad_pixels", None) or {source: [list(_STUCK)]}
            for row in manifest["records"]:
                row["bad_pixels"] = pixels[row["identity"]["source_id"]]
        elif mutation == "no-such-scan":
            manifest["bad_pixels"] = {"0" * 64: [list(_STUCK)]}
        elif mutation == "empty":
            manifest["bad_pixels"] = {}
        else:
            manifest["bad_pixels"] = {source: [[_STUCK[0], -1]]}
        del handle[name]
        handle.create_dataset(name, data=np.bytes_(canonical_frame_manifest(manifest).encode()))
    with pytest.raises(AnalysisArtifactInvalid, match="contributing"):
        read_analysis_artifact(path)


def test_records_past_the_saved_manifests_bound_are_refused_before_integrating(tmp_path, monkeypatch):
    """Codex review 1, finding 3: a result's frame records are one saved manifest of at most 64 MiB, with each scan's
    hot and dead pixels once, so a Run that could pass it is refused before integrating. Before the
    science read each record's thumbnail and screen verdict count at their longest: with the bound one byte under the
    manifest this Run saves, it is refused; with 400 bytes a record over, it saves the same manifest. The three
    projects' paths are as long, so their manifests are too."""
    from xrd_tools.io import analysis_stitch_auxiliary as auxiliary

    def form(name):
        return _edited_form(tmp_path / name, "multigeometry", _three_stuck, extra=3, hot_pixel_cutoff=100.,
                            unchanged_frames=5)

    size = len(_stitched(form("first")).payload.inspection.frame_manifest_json.encode())
    monkeypatch.setattr(auxiliary, "_MAX_MANIFEST_BYTES", size - 1)
    result, integrated = _run(form("under"))
    assert (result.terminal.code, integrated) == ("BAD_PIXELS_TOO_MANY", False)
    assert "MiB" in result.terminal.diagnostic
    monkeypatch.setattr(auxiliary, "_MAX_MANIFEST_BYTES", size + 400 * 5)
    assert len(_stitched(form("above")).payload.inspection.frame_manifest_json.encode()) == size


def test_an_oversized_table_is_refused_before_expanding_later_scans(tmp_path, monkeypatch):
    from xrd_tools.analysis.stitch_native import native_frame_members
    from xrd_tools.io import analysis_stitch_auxiliary as auxiliary

    form = _edited_form(tmp_path / "group", "multigeometry", scans="[1,2]", hot_pixel_cutoff=100.)
    for index, path in enumerate(sorted(Path(form.image_dir).glob("sample_scan2_*.raw"))):
        frame = np.fromfile(path, dtype=np.int32).reshape(form.detector_shape)
        frame[20, 40] = 60_000 + index
        frame.tofile(path)
    request, = prepare_stitch_tool(form).requests
    members = native_frame_members(request)
    source_base = request.manifest.project_root
    manifest = {"source_base": str(source_base), "records": members}
    table = {members[0]["identity"]["source_id"]: [list(_STUCK)],
             members[2]["identity"]["source_id"]: [[20, 40]]}
    members_only = auxiliary.frame_records_bound(members, (), source_base=source_base)
    table_bytes = len(auxiliary.canonical_frame_manifest({**manifest, "bad_pixels": table}).encode())
    base_bytes = len(auxiliary.canonical_frame_manifest(manifest).encode())
    assert auxiliary.frame_records_bound(members, table.items(), source_base=source_base) == (
            members_only + table_bytes - base_bytes)
    monkeypatch.setattr(auxiliary, "_MAX_MANIFEST_BYTES", members_only)
    expanded = []
    unravel = np.unravel_index

    def track_unravel(indices, *args, **kwargs):
        expanded.append(np.size(indices))
        return unravel(indices, *args, **kwargs)

    monkeypatch.setattr(np, "unravel_index", track_unravel)
    result, integrated = _run(form)
    assert (result.terminal.code, integrated) == ("BAD_PIXELS_TOO_MANY", False)
    assert expanded == [1]  # scan 1 already crosses the byte limit


def test_a_scans_records_share_one_list_of_its_pixels():
    """Codex review 1, finding 3: a scan's frame records share one list of its hot and dead pixels, which the writer
    saves once, and the Run's summary unites each scan's pixels once, so neither grows with its frames. Two scans of
    100 frames each, 2,000 pixels a scan (Eiger 4M coordinates), 1,000 of them in both."""
    import tracemalloc

    from xrd_tools.analysis.stitch_operation import _record_bad_pixels

    shape = (2167, 2070)
    chosen = np.random.default_rng(0).choice(shape[0] * shape[1], 3000, replace=False)
    first, second = np.sort(chosen[:2000]), np.sort(chosen[1000:])
    labels = tuple(range(200))
    records = [{"identity": {"contribution_index": index}} for index in labels]
    hot = {**dict.fromkeys(labels[:100], first), **dict.fromkeys(labels[100:], second)}  # an array a scan, as found
    tracemalloc.start()
    try:
        masked = _record_bad_pixels(records, labels, hot, shape)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    lists = [record["bad_pixels"] for record in records]
    assert all(pairs is lists[0] for pairs in lists[:100]) and all(pairs is lists[100] for pairs in lists[100:])
    for pairs, pixels in ((lists[0], first), (lists[100], second)):
        assert pairs == np.column_stack(np.unravel_index(pixels, shape)).tolist()
    rows, columns = np.unravel_index(np.sort(chosen), shape)
    assert masked == tuple(sorted(zip(columns.tolist(), rows.tolist())))
    assert peak < 2 << 20  # two scans' pairs and the summary, not one copy a frame (about 54 MiB)


def test_a_saved_plan_names_a_masking_rule_the_owner_takes():
    """A saved Stitch plan's record is checked without the owner (and numpy), from 5 Unchanged frames as the owner."""
    from xrd_tools.analysis.module_transaction import _bad_pixels_record
    from xrd_tools.corrections.hot_pixels import BadPixelPolicy

    record = BadPixelPolicy(100., True, 5).record()
    assert _bad_pixels_record(record) and not _bad_pixels_record({**record, "unchanged_frames": 4})


def test_each_scan_masks_its_own_hot_pixels(tmp_path):
    """Scan 2 is scan 1's frames without the stuck pixel: only scan 1's frames are masked. The result saves scan 1's
    pixels once, by its source, and none for scan 2; no frame record lists any (the maintainer, 2026-12-04: "Changing
    now means only one layout ever ships")."""
    result = _stitched(_edited_form(tmp_path / "group", "multigeometry", scans="[1,2]", hot_pixel_cutoff=100.))
    rows = result.payload.contributing_frames
    assert [(row["key"].split("/")[0], pixels) for row, pixels in zip(rows, _frame_pixels(result))] == [
        ("scan_1-1.1", [list(_STUCK)]), ("scan_1-1.1", [list(_STUCK)]), ("scan_2-2.1", None), ("scan_2-2.1", None)]
    manifest = _saved_frames(result)
    assert manifest.get("bad_pixels") == {rows[0]["identity"]["source_id"]: [list(_STUCK)]}
    assert rows[0]["identity"]["source_id"] != rows[2]["identity"]["source_id"]
    assert not any("bad_pixels" in row for row in manifest["records"])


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
