"""RSM-HKL-GRID-RANGE-1228 in Live: the provisional grid keeps a manual axis fixed at its range (it never grows along
it, while Auto axes grow as before). The finished result is the form's, as a Run's; this row does not drive it."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from tests.xdart.pages.live_per_scan_support import start_live
from tests.xdart.pages.live_preview_support import disable_preview, start_preview, unimplemented_preview
from tests.xdart.pages.test_live_per_scan_native import (  # noqa: F401
    _append_spec, _click_run, _rsm_form, _same_science, _stop_live, _ticks, _wait, make_page, qapp,
)
from tests.xdart.pages.test_live_preview_science import _next, _prefix, _raw, _rsm_acquisition
from tests.xdart.pages.test_rsm_grid_range_page_1228 import _manual
from tests.xdart.pages.test_rsm_page import _synthetic_source
from xrd_tools.io.analysis_artifact import AnalysisArtifactKind, read_analysis_artifact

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
