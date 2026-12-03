"""RSM-HKL-GRID-RANGE-1228 in Live: the provisional grid keeps a manual axis fixed at its range (it never grows along
it, while Auto axes grow as before). The finished result is the form's, as a Run's; this row does not drive it."""
from __future__ import annotations

from tests.xdart.pages.live_preview_support import start_preview, unimplemented_preview
from tests.xdart.pages.test_live_per_scan_native import _append_spec, _stop_live, make_page, qapp  # noqa: F401
from tests.xdart.pages.test_live_preview_science import _next, _prefix, _raw, _rsm_acquisition
from tests.xdart.pages.test_rsm_grid_range_page_1228 import _manual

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
