"""Mounted RSM Live grid ranges, including the RSM-FOURC-1230 mask crop and fourc acquisition."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.core.test_rsm_calibration_geometry import _write_partner
from tests.core.test_rsm_fourc_1230 import _record
from tests.xdart.pages.live_per_scan_support import start_live
from tests.xdart.pages.live_preview_support import disable_preview, start_preview, unimplemented_preview
from tests.xdart.pages.test_live_per_scan_native import (  # noqa: F401
    _append_spec, _click_run, _rsm_form, _same_science, _stop_live, _ticks, _wait, make_page, qapp,
)
from tests.xdart.pages.test_live_preview_science import _next, _prefix, _raw, _rsm_acquisition
from tests.xdart.pages.test_rsm_grid_range_page_1228 import _manual
from tests.xdart.pages.test_rsm_page import _synthetic_source
from xrd_tools.analysis.live_preview_grid import enclosing_preview_bounds
from xrd_tools.analysis.rsm_geometry_asset import capture_rsm_calibration_geometry
from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, read_analysis_artifact
from xrd_tools.session.instrument import InstrumentGeometry

pytestmark = unimplemented_preview

_H = (-100.0, 100.0)  # wide enough to hold the synthetic acquisition's H


def test_live_keeps_a_manual_axis_fixed_while_auto_axes_grow(qapp, make_page, tmp_path):
    page = make_page("rsm")
    spec, images = _rsm_acquisition(page, tmp_path, planned=6)
    _manual(page, 0, *_H)
    assert page.grid_ranges[0]._low.isEnabled()  # H manual (the form is built once a frame exists)
    _raw(images / f"{spec.stem}_scan1_0000.raw", 40)
    owner = start_preview(page, qapp)
    _next(page, owner, qapp, lambda: _prefix(owner, ("1.1", 0)))
    first = [tuple(map(float, pair)) for pair in owner.snapshot.bounds]
    assert first[0] == _H
    for label, angle in ((1, 0.001), (2, 55.0)):
        _append_spec(spec, f"{angle} 1 10 101\n")
        _raw(images / f"{spec.stem}_scan1_{label:04d}.raw", 40 + label)
        _next(page, owner, qapp, lambda: _prefix(owner, *(("1.1", i) for i in range(label + 1))))
        assert tuple(map(float, owner.snapshot.bounds[0])) == _H
    grown = [tuple(map(float, pair)) for pair in owner.snapshot.bounds]
    assert grown[1:] != first[1:]  # the Auto axes grew with the 55° point; H did not
    _stop_live(qapp, page)


def test_a_finished_live_scan_saves_and_reopens_the_manual_grid(qapp, make_page, tmp_path):
    _synthetic_source(tmp_path, full=True, scans=(1,))
    live = make_page("rsm")
    output = tmp_path / "live"
    _rsm_form(live, tmp_path, "1", output)
    _manual(live, 0, *_H)
    disable_preview(live)
    start_live(live)
    _ticks(live, qapp)
    _wait(qapp, live, lambda: live._shown_path is not None)
    saved = Path(live._shown_path)
    assert saved.parent == output
    _stop_live(qapp, live)

    finite = make_page("rsm")
    _rsm_form(finite, tmp_path, "1", tmp_path / "finite")
    _manual(finite, 0, *_H)
    _click_run(qapp, finite)
    expected = read_analysis_artifact(finite._shown_path, expected_kind=AnalysisArtifactKind.RSM)
    assert live.reopen(saved)
    _wait(qapp, live, lambda: not live.active())
    actual = live._results[live._shown_path]
    np.testing.assert_array_equal(dict(actual.axes)["h"][[0, -1]], _H)
    _same_science(actual, expected)


def test_c11b_fourc_live_uses_the_finite_masked_footprint(qapp, make_page, tmp_path):
    page = make_page("rsm")
    spec, images = _rsm_acquisition(page, tmp_path)
    spec.write_text(
        f"#F {spec.name}\n#E 1\n#D Mon Jan 15 10:30:00 2024\n#O0 energy  chi  phi  tth\n\n"
        "#S 1 ascan th 0 3 3 1\n#D Mon Jan 15 10:30:00 2024\n#P0 13000.007 7 0 30\n"
        "#G3 1 0 0 0 1 0 0 0 1\n#N 2\n#L th  Seconds\n0 1\n",
        encoding="utf-8",
    )
    _raw(images / f"{spec.stem}_scan1_0000.raw", 40)
    calibration = _write_partner(tmp_path, rotation=0, cch=(97.0, 243.0), shape=(195, 487),
                                 offsets=(0.0, 0.0), motors={"del": "tth", "nu": None})
    _record(calibration, InstrumentGeometry("fourc").to_record())
    capture_rsm_calibration_geometry(calibration.name, project_root=tmp_path)  # parent refuses fourc
    mask_path = tmp_path / "fourc-mask.npy"
    mask = np.ones((195, 487), dtype=bool)
    mask[40:150, 100:400] = False
    np.save(mask_path, mask)
    page.set_field("geometry_path", str(calibration))
    page.set_field("mask_path", str(mask_path))
    page.resolve_source()
    _wait(qapp, page, lambda: not page.active())
    owner = start_preview(page, qapp)
    _next(page, owner, qapp, lambda: _prefix(owner, ("1.1", 0)))
    snapshot = owner.snapshot
    assert np.any(np.isfinite(snapshot.intensity))
    assert not list((tmp_path / "live").glob("*.nexus")), "an in-progress scan is provisional"
    _stop_live(qapp, page)

    page.resolve_source()
    _wait(qapp, page, lambda: not page.active())
    finite = prepare_rsm_tool_v2(page.build_form())
    geometry = finite.request.plan.effective_geometry
    assert geometry.roi == (40, 150, 100, 400) and geometry.scattering_plane == "vertical"
    axis_names = finite.request.plan.coordinate_frame.axis_names
    footprint = dict(zip(axis_names, finite.summary.union_q_bounds, strict=True))
    # The first provisional grid deliberately adds headroom to the same data footprint.
    padded = enclosing_preview_bounds(footprint, frozenset(axis_names), prior=None)
    np.testing.assert_array_equal(snapshot.bounds, tuple(padded.values()))


def test_a_crop_fits_an_explicit_cap_below_the_mounted_full_frame_estimate(qapp, make_page, tmp_path):
    _synthetic_source(tmp_path, full=True, scans=(1,))
    page = make_page("rsm")
    _rsm_form(page, tmp_path, "1", tmp_path / "masked")
    page.set_field("adv_chunk", "1")
    page.set_field("adv_max_chunk_mib", "12")
    assert not page.run_bar.startButton.isEnabled()
    assert "Max chunk MiB" in page.run_bar.readinessLabel.full_text()

    mask_path = tmp_path / "chunk-crop.npy"
    mask = np.ones((195, 487), dtype=bool)
    mask[40:150, 100:400] = False
    np.save(mask_path, mask)
    page.set_field("mask_path", str(mask_path))
    # At the default correction settings the one-frame charge is 15 MiB before the crop and 10 MiB after it.
    assert page.run_bar.startButton.isEnabled(), page.run_bar.readinessLabel.full_text()  # parent: full-frame check
    _click_run(qapp, page)
    assert page.run_bar.readinessLabel.full_text().startswith("Saved ")
    assert Path(page._shown_path).is_file()

    refused = tmp_path / "refused"
    refused.mkdir()
    page.set_field("output_path", str(refused))
    page.set_field("adv_max_chunk_mib", "1")
    assert page.run_bar.startButton.isEnabled(), page.run_bar.readinessLabel.full_text()
    _click_run(qapp, page)
    status = page.run_bar.readinessLabel.full_text()
    assert "Max chunk MiB is 1" in status, status
    assert not list(refused.glob("*.nexus"))
