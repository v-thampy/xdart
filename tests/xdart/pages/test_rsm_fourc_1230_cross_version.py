"""Two-run RSM-FOURC-1230 Append compatibility check on one persistent test project.

Run stage 1 on the hot-pixels source tree and stage 2 on the new tree. Both
invocations use the same XDART_RSM_CROSS_VERSION_MAPS directory and the actual
mounted page. Set XDART_RSM_CROSS_VERSION_HOT_PIXELS=1 for the On and Off slots.
For the preserved pre-hot-pixels project, run stage 2 with that flag unset.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.core.test_rsm_fourc_1230 import RECT, SHAPE
from tests.xdart.pages.live_per_scan_support import start_live
from tests.xdart.pages.live_preview_support import disable_preview
from tests.xdart.pages.test_live_per_scan_native import (  # noqa: F401 (fixtures)
    _click_run, _rsm_form, _same_science, _shots, _stop_live, _ticks, _wait, make_page, qapp,
)
from tests.xdart.pages.test_rsm_page import _synthetic_source
from xrd_tools.corrections.hot_pixels import HOT_PIXEL_RULE
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, read_analysis_artifact


_CROP_LINE = (
    "Detector crop: rows 40–149, columns 100–399 of the stored image (33,000 of 94,284 mapped pixels), "
    "from the Mask File"
)
_SLOTS = ("rectangle", "interior")


def _cases():
    if os.environ.get("XDART_RSM_CROSS_VERSION_HOT_PIXELS") == "1":
        return tuple((f"{kind}-{masking.lower()}", kind, masking)
                     for masking in ("Off", "On") for kind in _SLOTS)
    return tuple((kind, kind, "Off") for kind in _SLOTS)


def _select_bad_pixels(page, masking):
    page.set_field("hot_pixels", masking)
    page.set_field("dead_pixels", masking)


def _target(page, masking):
    form = page.build_form()
    policy = form.conditioning.bad_pixels
    assert (policy.hot_cutoff is not None) == (masking == "On")
    assert policy.dead == (masking == "On")
    return Path(form.output_path)


def _assert_saved_bad_pixels(payload, masking):
    conditioning = json.loads(payload.provenance_json)["conditioning"]
    assert (conditioning["static_rule"] == HOT_PIXEL_RULE) == (masking == "On")
    assert conditioning.get("dead_pixels", False) == (masking == "On")


@pytest.fixture
def cross_version_project():
    folder = os.environ.get("XDART_RSM_CROSS_VERSION_MAPS")
    if not folder:
        pytest.skip("XDART_RSM_CROSS_VERSION_MAPS is unset (select a persistent cross-version test project)")
    project = Path(folder).expanduser().resolve()
    assert (Path.home() / "repos" / "tmp").resolve() in project.parents, project
    return project


def test_cross_version_stage1_saves_maps_with_the_old_mask_rule(qapp, make_page, cross_version_project):
    project = cross_version_project
    project.mkdir(parents=True, exist_ok=True)
    assert not any(project.iterdir()), f"Stage 1 requires a new project: {project}"
    _synthetic_source(project, full=True)
    row0, row1, col0, col1 = RECT
    rectangle = np.ones(SHAPE, dtype=np.uint8)
    rectangle[row0:row1, col0:col1] = 0
    interior = np.zeros(SHAPE, dtype=np.uint8)
    interior[100:105, 200:205] = 1
    page = make_page("rsm")
    label = page.run_bar.readinessLabel
    for slot, kind, masking in _cases():
        mask = rectangle if kind == "rectangle" else interior
        mask_path = project / f"{slot}.npy"
        np.save(mask_path, mask, allow_pickle=False)
        _rsm_form(page, project, "1", project / slot)
        _select_bad_pixels(page, masking)
        page.set_field("mask_path", str(mask_path))
        page.begin_preview()
        _wait(qapp, page, lambda: not page.active())
        assert label.full_text().startswith("Preview ready"), label.full_text()
        preview = page.preview_text.toPlainText()
        assert "Detector crop:" not in preview, preview
        page.preview_dialog.hide()
        target = _target(page, masking)
        _click_run(qapp, page)
        assert label.full_text() == f"Saved {target.name}", label.full_text()
        payload = read_analysis_artifact(target, expected_kind=AnalysisArtifactKind.RSM)
        assert payload.intensity.shape == (12, 16, 20)
        _assert_saved_bad_pixels(payload, masking)


def test_cross_version_stage2_preserves_old_maps_until_replace_or_mask_edit(qapp, make_page, cross_version_project):
    project = cross_version_project
    for slot, _kind, _masking in _cases():
        assert (project / slot).is_dir(), f"Stage 1 output folder is missing: {slot}"
        assert (project / f"{slot}.npy").is_file(), f"Stage 1 mask is missing: {slot}"
    assert (project / "source" / "RSM_synth").is_file(), "Stage 1 SPEC is missing"
    page = make_page("rsm")
    label = page.run_bar.readinessLabel
    for slot, kind, masking in _cases():
        output = project / slot
        mask_path = project / f"{slot}.npy"
        _rsm_form(page, project, "1", output)
        _select_bad_pixels(page, masking)
        page.set_field("mask_path", str(mask_path))
        page.begin_preview()
        _wait(qapp, page, lambda: not page.active())
        assert label.full_text().startswith("Preview ready"), label.full_text()
        lines = page.preview_text.toPlainText().splitlines()
        if kind == "rectangle":
            assert _CROP_LINE in lines, lines  # The old tree still previews the whole read region.
        else:
            assert not any(line.startswith("Detector crop:") for line in lines), lines
        page.preview_dialog.hide()
        target = _target(page, masking)
        before = _shots(output)  # inode, mtime and complete file bytes
        assert set(before) == {target.name}, f"Stage 1 map is missing: {target}"
        old = read_analysis_artifact(target, expected_kind=AnalysisArtifactKind.RSM)
        _assert_saved_bad_pixels(old, masking)

        assert page.run_bar.write_mode() == "Append"
        _click_run(qapp, page)
        assert label.full_text().startswith(f"Up to date · {target.name}"), label.full_text()
        assert _shots(output) == before

        disable_preview(page)
        start_live(page)
        try:
            _ticks(page, qapp)
            _wait(qapp, page, lambda: "1 consumed" in label.full_text() and "1 skipped" in label.full_text())
            assert _shots(output) == before
        finally:
            _stop_live(qapp, page)

        page.run_bar.writeModeButton.click()
        assert page.run_bar.write_mode() == "Overwrite"
        _click_run(qapp, page)
        assert label.full_text() == f"Saved {target.name}", label.full_text()
        replaced = _shots(output)
        assert replaced[target.name][0] != before[target.name][0]
        new = read_analysis_artifact(target, expected_kind=AnalysisArtifactKind.RSM)
        _assert_saved_bad_pixels(new, masking)
        if kind == "rectangle":
            assert any(not np.array_equal(before_axis, after_axis)
                       for (_, before_axis), (_, after_axis) in zip(old.axes, new.axes, strict=True))
        else:
            _same_science(new, old)

        page.run_bar.writeModeButton.click()
        assert page.run_bar.write_mode() == "Append"
        _click_run(qapp, page)
        assert label.full_text().startswith(f"Up to date · {target.name}"), label.full_text()
        assert _shots(output) == replaced
        original_stat = mask_path.stat()
        original = mask_path.read_bytes()
        try:
            np.save(mask_path, np.roll(np.load(mask_path, allow_pickle=False), 12, axis=1), allow_pickle=False)
            _click_run(qapp, page)
            assert label.full_text() == f"Saved {target.name}", label.full_text()
            assert _shots(output)[target.name][0] != replaced[target.name][0]
        finally:
            mask_path.write_bytes(original)
            os.utime(mask_path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
