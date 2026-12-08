"""Region Follow view preserves the actual fitted plane, source, and protected axes.

A Main view push that changes the fitted plane clears its fit, a box edit keeps
the same source's fit, and only that source's current box can supply Batch seeds.
An axis with fewer than two visible bin centres keeps its range through trimming.
"""

import pytest

from tests.core.test_fit_sources_1230 import rsm_payload
from tests.xdart.scattering.test_ranges_from_view_1229 import (
    _bounds, _data_parts, _inside, _notches, _point, _region_window, _type_bounds, _type_line, _until, qapp,
)
from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _provider, _volume, close, settle
from xdart.gui.analysis.region_fit_window import RegionFitWindow


def test_main_view_bounds_push_that_restores_the_page_plane_clears_the_manual_plane_fit(qapp, tmp_path):
    window, axes, payload = _region_window(qapp, tmp_path, 2, start="Main view", shape=(17, 17, 17))
    try:
        path = payload.inspection.path
        box = {name: (float(axis[0]), float(axis[-1])) for name, axis in zip("hkl", axes, strict=True)}
        window.set_main_view(tuple(box.items()), indices=(8, 8, 11), result=path, mean=False)
        settle(qapp, window)
        _type_line(window.rows["index"].editor, "12")
        settle(qapp, window)
        window.fit_button.click()
        settle(qapp, window)
        assert window.outcome is not None, window.status.text()
        assert dict(window.host.shown_snapshot.key.selection)["coordinate"] == axes[2][12]

        box["h"] = (-1.0, 1.5)
        window.set_main_view(tuple(box.items()), indices=(8, 8, 11), result=path, mean=False)
        settle(qapp, window)
        assert dict(window.host.snapshot.key.selection)["coordinate"] == axes[2][11]
        assert window.outcome is None, "the page and the old fit now select different planes"
        assert "Next fit:" not in window.status.text()
    finally:
        close(qapp, window)


@pytest.mark.parametrize("same_result", [True, False], ids=["same-source", "other-source"])
def test_batch_fit_custody_uses_source_identity_and_box(qapp, tmp_path, same_result):
    axes = _axes((30, 32, 34))
    one = rsm_payload(tmp_path, axes, _volume(axes, (0.6, -0.7, 0.9)), name="current.nexus")
    two = rsm_payload(tmp_path, axes, _volume(axes, (0.35, -0.5, 0.9)), name="other.nexus")
    last = one if same_result else two
    payloads = ((two, None), (one, None)) if same_result else ((one, None), (two, None))
    window = RegionFitWindow(ndim=2)
    try:
        window.rows["start"].editor.setCurrentText("Brightest spot")
        window.configure_batch(_provider(payloads), source_root=tmp_path)
        window.resize(1400, 1000)
        window.show()
        window.show_result(two.inspection.path, two)
        settle(qapp, window)
        window.show_result(one.inspection.path, one)
        settle(qapp, window)
        native_key = window.host.snapshot.key
        automatic_seed = dict(window.run_settings("fit"))["seeds"][0][1]
        window.batch_btn.click()
        settle(qapp, window, limit=120)
        assert all(outcome.ok for outcome in window.host.outcomes)
        fitted_key = window.host.shown_snapshot.key
        assert fitted_key.result_identity == last.inspection.path
        assert fitted_key.selection == native_key.selection

        if same_result:
            assert fitted_key.generation != native_key.generation, "the two request owners count independently"
            fitted = window.outcome
            low, high = _bounds(window)["h"]
            _type_bounds(window.range_rows["h"], (low, high - 0.3))
            settle(qapp, window)
            assert window.outcome is fitted, "the fit uses this same recorded input"
        else:
            fitted_centre = tuple(parameter.value for parameter in window.outcome.components[0].center)
            assert abs(fitted_centre[0] - automatic_seed[0]) > 0.1
            window.batch_btn.click()
            settle(qapp, window, limit=120)
            seed = dict(window.host.held_receipt.request.settings)["seeds"][0][1]
            assert seed == pytest.approx(automatic_seed), "a different source's fit does not seed this source's box"
        assert window.host.holds_batch and len(window.host.outcomes) == 2
    finally:
        close(qapp, window)


def test_follow_view_leaves_the_one_visible_bin_axis_untrimmed(qapp, tmp_path):
    def masked(axes):
        values = _volume(axes, (0.6, -0.7, 0.9))
        values[:3, :, :] = float("nan")
        return values

    window, axes, _payload = _region_window(qapp, tmp_path, 2, data=masked, start="Brightest spot", shape=(17, 17, 17))
    try:
        _type_bounds(window.range_rows["h"], (float(axes[0][0]), float(axes[0][-1])))
        settle(qapp, window)
        before = _bounds(window)
        assert before["h"] == (-2.0, 2.0)
        widget, box = _data_parts(window)
        box.setXRange(-0.05, 0.05, padding=0)
        _notches(widget, _point(widget, box), count=2)
        reported = box.viewRange()
        assert _inside(axes[0], *reported[0]).size == 1, reported
        assert 2 <= _inside(axes[1], *reported[1]).size < axes[1].size, reported
        assert _until(qapp, lambda: _bounds(window)["k"] != before["k"])
        settle(qapp, window)
        assert _bounds(window)["h"] == before["h"], "trimming touches only an eligible axis"
    finally:
        close(qapp, window)
