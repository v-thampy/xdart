"""HOT-PIXEL-MASK-1229, RSM: each scan's hot and dead pixels are found once, from its first Unchanged frames (all of a
shorter scan's), and masked in every frame (the maintainer, 2026-12-04: "Compute once from the first N frames"). Masking
off keeps 1.2.28's identity; a dead pixel reads RSM's Offset, which RSM adds first."""
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

import xrd_tools.analysis.rsm_operation as rsm_operation
from tests.core.test_rsm_operation import _synthetic_spec_source, _synthetic_volume
from xrd_tools.analysis.module_transaction import ModuleDisposition
from xrd_tools.analysis.rsm_operation import (
    RSMImageConditioning, prepare_rsm_operation, rsm_static_hot_mask, run_rsm_operation, run_rsm_operation_v2,
)
from xrd_tools.analysis.rsm_values import RSMFrameSelector, prepare_rsm_tool_v2
from xrd_tools.corrections.hot_pixels import BadPixelPolicy, HOT_PIXEL_RULE
from xrd_tools.sources.spec import SpecSource


def test_masking_off_keeps_the_conditioning_identity_and_on_names_the_policy():
    off = RSMImageConditioning(1e-6, None, None)
    assert off.bad_pixels == BadPixelPolicy() and not off.bad_pixels.active
    assert off._canonical_value() == (1e-6, None, None, "exact-all-frames-static-hot-v1")  # 1.2.28's value
    assert RSMImageConditioning(1e-6, None, None, False, 12)._canonical_value() == off._canonical_value()
    on = RSMImageConditioning(1e-6, None, 100., True)
    assert on.bad_pixels == BadPixelPolicy(100., True, 10)
    assert on._canonical_value() == (1e-6, None, 100., HOT_PIXEL_RULE, True, 10)
    assert RSMImageConditioning(1e-6, None, 100., True, 12)._canonical_value() != on._canonical_value()
    assert RSMImageConditioning(1e-6, None, None, True).bad_pixels.active
    with pytest.raises(ValueError, match="at least 5"):
        RSMImageConditioning(1e-6, None, 100., False, 4)
    assert rsm_operation._conditioning_provenance(RSMImageConditioning(1e-6, None, 100., True, 12)) == {
        "additive_offset": 1e-6, "high_threshold": None, "static_hot_threshold": 100., "static_rule": HOT_PIXEL_RULE,
        "dead_pixels": True, "unchanged_frames": 12}
    assert rsm_operation._conditioning_provenance(off) == {  # as 1.2.28 recorded it
        "additive_offset": 1e-6, "high_threshold": None, "static_hot_threshold": None,
        "static_rule": "exact-all-selected-frames-static-hot-v1"}


def _frames(shape=(4, 5)):
    """Six frames: pixel (2, 2) stuck high in the first five only, pixel (1, 3) dead throughout."""
    frames = []
    for index in range(6):
        frame = np.full(shape, 30 + index, dtype=np.uint16)
        frame[2, 2] = 500 if index < 5 else 33
        frame[1, 3] = 0
        frames.append(frame)
    return frames


@pytest.mark.parametrize(("hot", "dead", "unchanged", "expected", "loads"), (
    (100., True, 5, [[1, 3], [2, 2]], [*range(5), *range(6)]),  # from the first five: (2, 2) hot in all, (1, 3) dead
    (100., False, 5, [[2, 2]], [*range(5), *range(6)]),
    (None, True, 5, [[1, 3]], [*range(5), *range(6)]),
    (100., True, 6, [[1, 3]], [*range(6), *range(6)]),  # all six: (2, 2) is hot in 5 of 6, under 90 %
))
def test_a_scans_pixels_are_found_once_from_its_first_unchanged_frames(tmp_path, monkeypatch, hot, dead, unchanged,
                                                                      expected, loads):
    real = tifffile.imwrite

    def ours(path, _frame, *args, **kwargs):  # the fixture's frames are written before its source is captured
        return real(path, _frames()[int(Path(path).stem.rsplit("_", 1)[-1])], *args, **kwargs)

    monkeypatch.setattr(tifffile, "imwrite", ours)
    source, output, plan, _ = _synthetic_spec_source(tmp_path, selected=tuple(range(6)), points=6)
    monkeypatch.setattr(tifffile, "imwrite", real)
    conditioning = RSMImageConditioning(1.0e-6, 2.0e10, hot, dead, unchanged)
    request = prepare_rsm_operation(source, output, replace(plan, conditioning=conditioning), project_root=tmp_path)
    seen, captured = [], {}
    original = SpecSource.load_frame

    def counting(self, label):
        seen.append(label)
        return original(self, label)

    def capture(plan, source, *, scan_labels=None):
        list(source.iter_chunks(plan.chunk_size))
        captured["mask"] = plan.static_mask
        return SimpleNamespace(payload=_synthetic_volume(request))

    monkeypatch.setattr(SpecSource, "load_frame", counting)
    monkeypatch.setattr(rsm_operation, "run_rsm", capture)
    result = run_rsm_operation(request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED
    assert seen == loads  # the mask reads the first Unchanged frames, then the science reads every frame
    assert np.argwhere(captured["mask"]).tolist() == expected


def test_the_notebook_mask_reads_only_the_first_unchanged_frames():
    pulled = []

    def chunks():
        for index, frame in enumerate(_frames()):
            pulled.append(index)
            yield frame[None].astype(float)

    mask = rsm_static_hot_mask(chunks(), RSMImageConditioning(1e-6, None, 100., True, 5))
    assert pulled == [0, 1, 2, 3, 4]
    assert np.argwhere(mask).tolist() == [[1, 3], [2, 2]]


def test_each_v2_member_reads_its_first_unchanged_frames_for_its_mask(tmp_path, monkeypatch):
    """Two six-point members: each member's mask comes from its own first five frames (a dead pixel and a pixel stuck
    high in those five frames only), the science reads all six, and the attestation names the rule."""
    from tests.core.test_rsm_operation_r2 import _form, _write_member

    monkeypatch.setattr(rsm_operation, "_resolve_exact_rsm_q_bounds_active",
                        lambda *_args, **_kwargs: ((-8.0, 8.0), (-8.0, 8.0), (-8.0, 8.0)))
    members = []
    for ordinal in (0, 1):
        member = _write_member(tmp_path, ordinal)
        spec = Path(member.spec_path)
        spec.write_text(spec.read_text(encoding="utf-8") + "".join(f"{ordinal + label}.0 3 30 120\n"
                                                                    for label in range(2, 6)),
                        encoding="utf-8", newline="\n")
        for label in range(2, 6):
            tifffile.imwrite(Path(member.image_dir) / f"member{ordinal}_{label:04d}.tif",
                             np.zeros((4, 5), dtype=np.uint16))
        members.append(replace(member, frame_selector=RSMFrameSelector(0, 5, 1)))
    form = replace(_form(tmp_path, tuple(members)), conditioning=RSMImageConditioning(0.0, None, 100.0, True, 5))
    prepared = prepare_rsm_tool_v2(form).request
    r0, _r1, c0, _c1 = prepared.plan.effective_geometry.roi
    loads = []

    def frames(self, label):
        ordinal = int(str(self.name).split(" [", 1)[0].rsplit("_", 1)[-1])
        loads.append((ordinal, int(label)))
        frame = np.full((195, 487), 10. + ordinal + int(label))
        frame[r0 + 5 + ordinal, c0 + 5] = 500. if int(label) < 5 else 12.
        frame[r0 + 9, c0 + 9 + ordinal] = 0.
        return frame

    monkeypatch.setattr(SpecSource, "load_frame", frames)
    result = run_rsm_operation_v2(prepared)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    for ordinal in (0, 1):
        mine = [label for owner, label in loads if owner == ordinal]
        assert mine[:5] == [0, 1, 2, 3, 4] and sorted(mine[5:]) == [0, 1, 2, 3, 4, 5], mine
    masks = json.loads(result.payload.execution_attestation_json)["member_masks"]
    assert [item["mask_policy"] for item in masks] == [HOT_PIXEL_RULE] * 2
    assert [item["full_masked_pixel_count"] for item in masks] == [2, 2]
    assert masks[0]["full_raw_digest"] != masks[1]["full_raw_digest"]


def test_a_notebook_restores_rsm_conditioning_from_before_and_after_1229(tmp_path):
    """1.2.28 wrote three conditioning fields; they restore with Mask dead pixels off. The new fields round-trip, and
    off or default ones are left out, as before."""
    from xrd_tools.notebooks.operation_replay import _decode, _encode

    old = {"$type": "RSMImageConditioning",
           "fields": {"additive_offset": 1e-6, "high_threshold": None, "static_hot_threshold": 100.0}}
    assert _decode(old, tmp_path, tmp_path) == RSMImageConditioning(1e-6, None, 100.)
    for value, written in ((RSMImageConditioning(1e-6, None, 100.), set()),
                           (RSMImageConditioning(1e-6, None, None, True), {"dead_pixels"}),
                           (RSMImageConditioning(1e-6, None, 100., True, 12), {"dead_pixels", "unchanged_frames"})):
        encoded = json.loads(json.dumps(_encode(value, tmp_path)))
        assert set(encoded["fields"]) == {"additive_offset", "high_threshold", "static_hot_threshold", *written}
        assert _decode(encoded, tmp_path, tmp_path) == value


@pytest.mark.parametrize("brighter", (2, 1))
@pytest.mark.parametrize(("operation", "masked"), (("average", 2), ("difference", 1), ("select", 2)))
def test_a_grouped_members_dead_pixel_is_found_unless_its_points_are_differences(tmp_path, monkeypatch, operation,
                                                                               masked, brighter):
    """A grouped member, two images a point and five points, at RSM's default Offset: (100, 200) reads 0 in every image
    beside lit pixels, and (50, 50) is stuck high in every Image 2. An Average or Select point masks both. A Difference
    point (Image 2 - Image 1) masks the hot pixel only: a working pixel reading the same in both images reads 0 there
    as a dead one does, so its dead pixels are not looked for (the maintainer, 2026-12-04: "Skip for Difference"),
    whichever image is brighter."""
    from tests.core.test_rsm_point_images import SHAPE, _form, _member
    from xrd_tools.sources.point_images import PointImagePolicy

    monkeypatch.setattr(rsm_operation, "_resolve_exact_rsm_q_bounds_active",
                        lambda *_args, **_kwargs: ((-8.0, 8.0), (-8.0, 8.0), (-8.0, 8.0)))
    images = []
    for index in range(10):
        image = np.full(SHAPE, 40 if (index % 2 == 0) == (brighter == 1) else 20, np.uint16)
        image[100, 200] = 0
        if index % 2:
            image[50, 50] = 5000
        images.append(image)
    member = _member(tmp_path, "grouped", images, PointImagePolicy(2, operation, image_index=2).to_dict(), points=5)
    form = replace(_form(tmp_path, member, "grouped-result", offset=1e-6),
                   conditioning=RSMImageConditioning(1e-6, None, 100., True, 5))
    result = run_rsm_operation_v2(prepare_rsm_tool_v2(form).request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    masks = json.loads(result.payload.execution_attestation_json)["member_masks"]
    assert [item["full_masked_pixel_count"] for item in masks] == [masked]


def test_a_difference_member_with_hot_pixels_off_reads_no_frames_and_masks_none(tmp_path, monkeypatch):
    """Mask hot pixels off and Mask dead pixels on: a member of Difference points looks for nothing
    (``BadPixelPolicy.for_points``), so its mask pass reads none of its frames, and the Run commits with its zero at
    (100, 200) kept."""
    from tests.core.test_rsm_point_images import SHAPE, _form, _member
    from xrd_tools.sources.point_images import PointImagePolicy

    monkeypatch.setattr(rsm_operation, "_resolve_exact_rsm_q_bounds_active",
                        lambda *_args, **_kwargs: ((-8.0, 8.0), (-8.0, 8.0), (-8.0, 8.0)))
    images = []
    for index in range(10):
        image = np.full(SHAPE, 40 if index % 2 else 20, np.uint16)
        image[100, 200] = 0
        images.append(image)
    member = _member(tmp_path, "grouped", images, PointImagePolicy(2, "difference").to_dict(), points=5)
    form = replace(_form(tmp_path, member, "grouped-result", offset=1e-6),
                   conditioning=RSMImageConditioning(1e-6, None, None, True, 5))
    reads, load = [], rsm_operation._load_rsm_v2_raw_chunk

    def counted(*args, science, **kwargs):
        reads.append(science)
        return load(*args, science=science, **kwargs)

    monkeypatch.setattr(rsm_operation, "_load_rsm_v2_raw_chunk", counted)
    progress = []
    result = run_rsm_operation_v2(prepare_rsm_tool_v2(form).request, progress_callback=progress.append)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    masks = json.loads(result.payload.execution_attestation_json)["member_masks"]
    assert [item["full_masked_pixel_count"] for item in masks] == [0]
    assert reads and all(reads), reads  # the science's reads only
    assert {item.total for item in progress} == {9}  # five science frames plus four fixed stages
    assert all(item.stage != "static-mask" for item in progress)


def test_a_calibrated_detector_gap_is_no_ones_neighbour(tmp_path, monkeypatch):
    """Codex review 1, finding 5: the calibrated detector's gaps are invalid in the mask evidence as in the science
    (S3c), whatever they read. Row 101 is a gap reading 65535, this detector's maximum, in every frame: none of it is
    hot (it is unchanged above the cutoff), (100, 200), stuck high with counts that vary beside it, is, and (102, 300),
    reading 0 beside it, is kept (a neighbour invalid in every frame counts nothing)."""
    from tests.core.test_rsm_point_images import SHAPE, _form, _member

    monkeypatch.setattr(rsm_operation, "_resolve_exact_rsm_q_bounds_active",
                        lambda *_args, **_kwargs: ((-8.0, 8.0), (-8.0, 8.0), (-8.0, 8.0)))
    gaps = np.zeros(SHAPE, dtype=bool)
    gaps[101] = True
    gaps.setflags(write=False)
    monkeypatch.setattr(rsm_operation, "rsm_calibration_detector_mask", lambda _receipt: gaps)
    images = []
    for index in range(5):
        image = np.full(SHAPE, 40 + index, np.uint16)
        image[101], image[100, 200], image[102, 300] = 65535, 500 + index, 0
        images.append(image)
    member = _member(tmp_path, "gapped", images, points=5)
    form = replace(_form(tmp_path, member, "gapped-result", offset=1e-6),
                   conditioning=RSMImageConditioning(1e-6, None, 100., True, 5))
    request = prepare_rsm_tool_v2(form).request
    assert request.plan.detector_mask is gaps
    found, derive = [], rsm_operation._derive_rsm_v2_static_mask

    def capture(*args, **kwargs):
        full, cropped, receipt = derive(*args, **kwargs)
        found.append(np.argwhere(full).tolist())
        return full, cropped, receipt

    monkeypatch.setattr(rsm_operation, "_derive_rsm_v2_static_mask", capture)
    result = run_rsm_operation_v2(request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    assert found == [[[100, 200]]]
