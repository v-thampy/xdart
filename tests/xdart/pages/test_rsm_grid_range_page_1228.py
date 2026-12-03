"""RSM-HKL-GRID-RANGE-1228 on the RSM page (relayed, 2026-12-02: "the hkl ranges should be three options for h, k and
l ranges. these can be like the q, chi ranges in Int ... with the option to set them manually or auto like in Int";
"this should go right under the Grid in the processing panel"; his pick "Back to Auto (Recommended)": a Coordinates
change returns all three to Auto).

Three of Int's RangeRows, built by Int's processing composer directly under the Grid row, H, K and L (the Coordinates'
axes as the Grid labels follow them), each Low – High with Int's Auto toggle, Auto by default. The rows are driven by
gestures: the Auto toggle clicked, bounds typed and committed with Return.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtTest

from xdart.gui.tools import rsm_owner
from xrd_tools.rsm.coordinate_frame import RSMCoordinateFrame
from tests.xdart.pages.test_rsm_page import (  # noqa: F401
    _close, _page, _synthetic_source, _wait, _with_source, qapp,
)

def _rows(page):
    """The three range rows, H, K and L (Int's RangeRows, as the page holds Stitch's radial_range)."""
    return page.grid_ranges


def _manual(page, axis, low=None, high=None):
    """Turn an axis's Auto off with Int's toggle and type its bounds, each committed with Return."""
    row = _rows(page)[axis]
    if not row._low.isEnabled():
        row._toggle[1].click()
    for editor, value in ((row._low, low), (row._high, high)):
        if value is None:
            continue
        editor.setFocus()
        editor.selectAll()
        QtTest.QTest.keyClicks(editor, repr(float(value)) if not isinstance(value, str) else value)
        QtTest.QTest.keyClick(editor, QtCore.Qt.Key.Key_Return)


def test_three_range_rows_sit_under_grid_follow_coordinates_default_to_auto_and_have_tips(qapp, tmp_path):
    page = _page(qapp)
    page.resize(1400, 1000)
    page.show()
    try:
        rows = _rows(page)
        assert len(rows) == 3
        grid = page._rows["grid_h"].parentWidget()  # Int's count row: the Grid
        holder = grid.parentWidget()
        assert all(row.parentWidget() is holder for row in rows)  # in the Processing card, beside the Grid
        layout = holder.layout()  # the card's rows in order (it stays hidden until a Project is chosen)
        index = layout.indexOf(grid)
        assert index >= 0 and [layout.indexOf(row) for row in rows] == [index + 1, index + 2, index + 3]
        assert [row.label.text() for row in rows] == ["H", "K", "L"]
        for row in rows:
            assert not row._low.isEnabled() and not row._high.isEnabled()  # Auto by default greys the bounds
            assert "Auto" in row.toolTip()
            assert row._toggle[1].toolTip()
        page.set_field("coordinates", RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU.display_name)
        assert [row.label.text() for row in rows] == list(RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU.axis_labels)
    finally:
        _close(page, qapp)


def test_a_manual_range_is_typed_on_the_rows_and_reaches_the_form(qapp, tmp_path):
    page = _page(qapp)
    try:
        _synthetic_source(tmp_path)
        _with_source(page, tmp_path, scans="1")
        assert page.build_form().grid_range is None
        _manual(page, 0, 0.25, 0.75)
        assert page.build_form().grid_range == ((0.25, 0.75), None, None)
        _manual(page, 2, -1.5, 2.5)
        assert page.build_form().grid_range == ((0.25, 0.75), None, (-1.5, 2.5))
        _rows(page)[0]._toggle[1].click()  # H back to Auto: its typed bounds are kept but not used
        assert page.build_form().grid_range == (None, None, (-1.5, 2.5))
        assert _rows(page)[0]._low.text()  # kept for the next time Auto is turned off
    finally:
        _close(page, qapp)


def test_the_readiness_line_names_the_axis_of_a_refused_range(qapp, tmp_path):
    page = _page(qapp)
    label = page.run_bar.readinessLabel
    try:
        _synthetic_source(tmp_path)
        _with_source(page, tmp_path, scans="1")
        _manual(page, 1)  # K's Auto off with no bounds yet
        assert "Grid range K: enter Low and High" in label.full_text(), label.full_text()
        _manual(page, 1, 0.5, 0.25)
        assert "Grid range K: Low must be below High" in label.full_text(), label.full_text()
        with pytest.raises(ValueError, match="Grid range K"):
            page.build_form()
        _manual(page, 1, 0.5, 0.5 + 1e-9)  # 40 points cannot be told apart in float32
        assert "Grid range K: too narrow for 40 points" in label.full_text(), label.full_text()
        _manual(page, 1, 0.25, 0.5)
        assert "Grid range" not in label.full_text()
        assert page.build_form().grid_range == (None, (0.25, 0.5), None)
    finally:
        _close(page, qapp)


@pytest.mark.parametrize("invalid", ("wide", "inf"))
def test_a_rejected_edit_cannot_run_with_the_previous_manual_range(qapp, tmp_path, invalid):
    page = _page(qapp)
    page.show()
    try:
        _synthetic_source(tmp_path)
        _with_source(page, tmp_path, scans="1")
        _manual(page, 0, 0.25, 0.75)
        assert page.run_bar.startButton.isEnabled()
        _manual(page, 0, high=invalid)
        assert not page.run_bar.startButton.isEnabled()
        assert "Grid range H High: enter a finite number" in page.run_bar.readinessLabel.full_text()
        with pytest.raises(ValueError, match="Grid range H High"):
            page.build_form()
        page.begin_preview()
        _wait(page, qapp, lambda: not page.active())
        assert not page.preview_text.toPlainText()
        assert page.settings()["fields"]["h_range_high"] == 0.75
        _manual(page, 0, high=0.75)
        assert page.run_bar.startButton.isEnabled()
        assert page.build_form().grid_range == ((0.25, 0.75), None, None)
    finally:
        _close(page, qapp)


def test_grid_range_validation_does_not_allocate_for_an_invalid_count(qapp, tmp_path):
    page = _page(qapp)
    try:
        _synthetic_source(tmp_path)
        _with_source(page, tmp_path, scans="1")
        _manual(page, 0, 0.5, 0.500005)  # 40 points fit in float32, but 1,000 would collapse
        page.set_field("grid_k", "400")
        assert "Grid range" not in page.run_bar.readinessLabel.full_text()
        page.set_field("grid_h", "1000")  # the per-axis counts are valid, but 1000 × 400 × 40 exceeds the cap
        status = page.run_bar.readinessLabel.full_text()
        assert "Grid must contain at most 8,000,000 voxels" in status
        assert "Grid range H" not in status and not page.run_bar.startButton.isEnabled()
    finally:
        _close(page, qapp)


def test_a_coordinates_change_returns_every_range_to_auto(qapp, tmp_path):
    page = _page(qapp)
    try:
        _synthetic_source(tmp_path)
        _with_source(page, tmp_path, scans="1")
        _manual(page, 0, 0.25, 0.75)
        _manual(page, 1, 0.1, 0.2)
        page.set_field("coordinates", RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU.display_name)
        assert page.build_form().grid_range is None
        assert not any(row._low.isEnabled() for row in _rows(page))
        assert [(row._low.text(), row._high.text()) for row in _rows(page)] == [("", "")] * 3  # other axes' bounds
    finally:
        _close(page, qapp)


def test_preview_hints_the_datas_range_and_turning_auto_off_fills_it(qapp, tmp_path):
    """After Preview each Auto row's grey hint is the data's range (the union over the queue's RSMs: the range one
    manual setting would need to cover them all); turning Auto off with blank bounds fills them from it."""
    page = _page(qapp)
    try:
        _synthetic_source(tmp_path, full=True)
        _with_source(page, tmp_path, scans="1,2")
        from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
        summaries = [prepare_rsm_tool_v2(form).summary for form in page.build_forms()]  # the oracle, headless
        assert len(summaries) == 2
        page.begin_preview()
        _wait(page, qapp, lambda: not page.active() and "Grid range:" in page.preview_text.toPlainText())
        union = tuple((min(item.union_q_bounds[axis][0] for item in summaries),
                       max(item.union_q_bounds[axis][1] for item in summaries)) for axis in range(3))
        for row, (low, high) in zip(_rows(page), union, strict=True):
            assert (row._low.placeholderText(), row._high.placeholderText()) == (f"{low:.6g}", f"{high:.6g}")
        _manual(page, 0)
        assert page.build_forms()[0].grid_range == (union[0], None, None)
        assert page.build_forms()[1].grid_range == (union[0], None, None)  # one setting for the queue
    finally:
        _close(page, qapp)


def test_a_queues_hint_is_its_own_even_when_its_first_rsm_is_refused(qapp, tmp_path):
    """The hint is the last Preview's: a queue whose first RSM is refused does not join its range to an earlier
    gesture's."""
    from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused, prepare_rsm_tool_v2
    refusing = []

    def preflight(form, **kwargs):
        if Path(form.output_path) in refusing:
            raise RSMToolPreflightRefused("RSM_GRID_RANGE_OUTSIDE_DATA", "refused for this row")
        return prepare_rsm_tool_v2(form, **kwargs)
    page = _page(qapp, owner=rsm_owner.RSMToolOwner.v2(preflight_runner=preflight))
    try:
        _synthetic_source(tmp_path, scans=(1, 2, 3), full=True)
        _with_source(page, tmp_path, scans="1")
        earlier = prepare_rsm_tool_v2(page.build_form()).summary.union_q_bounds
        page.begin_preview()
        _wait(page, qapp, lambda: not page.active() and "Grid range:" in page.preview_text.toPlainText())
        page.set_field("scan", "2,3")
        page.resolve_source()
        second, third = page.build_forms()
        refusing.append(Path(second.output_path))
        own = prepare_rsm_tool_v2(third).summary.union_q_bounds  # the oracle, headless
        assert own != earlier  # else the row could not tell a stale join from the queue's own range
        page.begin_preview()
        _wait(page, qapp, lambda: not page.active() and Path(third.output_path).name in page.preview_text.toPlainText())
        for row, (low, high) in zip(_rows(page), own, strict=True):
            assert (row._low.placeholderText(), row._high.placeholderText()) == (f"{low:.6g}", f"{high:.6g}")
    finally:
        _close(page, qapp)


def test_run_grids_a_manual_range_append_skips_it_in_a_fresh_page_and_a_changed_range_regrids(qapp, tmp_path):
    page = _page(qapp)
    label = page.run_bar.readinessLabel
    fresh = None
    try:
        _synthetic_source(tmp_path, full=True)
        _with_source(page, tmp_path, scans="1")
        output = Path(page.build_form().output_path)
        page.begin_run()  # Auto first: the data's H axis
        _wait(page, qapp, lambda: page.shown is not None and not page.active())
        auto_h = np.asarray(dict(page.shown[0].axes)["h"], dtype=float)
        low, high = float(auto_h[0] + 0.25 * (auto_h[-1] - auto_h[0])), float(auto_h[0] + 0.75 * (auto_h[-1] - auto_h[0]))
        _manual(page, 0, low, high)
        page.begin_run()  # a changed range: Append grids it again
        _wait(page, qapp, lambda: not page.active() and np.isclose(dict(page.shown[0].axes)["h"][0], low))
        np.testing.assert_array_equal(dict(page.shown[0].axes)["h"], np.linspace(low, high, 40).astype(np.float32))
        revision = (output.stat().st_ino, output.stat().st_mtime_ns)
        fresh = _page(qapp)
        fresh.apply_settings(page.settings())  # the same inputs, reopened
        fresh.resolve_source()
        assert fresh.build_form().grid_range == ((low, high), None, None)
        fresh.begin_run()
        _wait(fresh, qapp, lambda: "Up to date" in fresh.run_bar.readinessLabel.full_text() and not fresh.active())
        assert (output.stat().st_ino, output.stat().st_mtime_ns) == revision
        _manual(page, 0, low, 0.5 * (low + high))
        page.begin_run()
        _wait(page, qapp, lambda: not page.active() and output.stat().st_ino != revision[0])
        assert "Saved" in label.full_text(), label.full_text()
    finally:
        if fresh is not None:
            _close(fresh, qapp)
        _close(page, qapp)


def test_saved_settings_keep_the_ranges_and_an_older_document_keeps_the_pages_own(qapp, tmp_path):
    page = _page(qapp)
    other = _page(qapp)
    try:
        _synthetic_source(tmp_path)
        _with_source(page, tmp_path, scans="1")
        _manual(page, 0, 0.25, 0.75)
        _manual(page, 2, -1.5, 2.5)
        document = page.settings()
        other.apply_settings(document)
        other.resolve_source()
        assert [row._low.isEnabled() for row in _rows(other)] == [True, False, True]
        assert other.build_form().grid_range == ((0.25, 0.75), None, (-1.5, 2.5))
        older = _without_ranges(document)
        fresh = _page(qapp)
        try:
            fresh.apply_settings(older)
            fresh.resolve_source()
            assert fresh.build_form().grid_range is None  # an older document: the page's own (Auto on a fresh page)
            assert not any(row._low.isEnabled() for row in _rows(fresh))
        finally:
            _close(fresh, qapp)
    finally:
        _close(other, qapp)
        _close(page, qapp)


def _without_ranges(document):
    """``document`` as saved before 1.2.28: no range field."""
    import copy
    older = copy.deepcopy(document)

    def strip(node):
        if isinstance(node, dict):
            for key in [key for key in node if "_range_" in str(key)]:
                del node[key]
            for value in node.values():
                strip(value)
        elif isinstance(node, list):
            for value in node:
                strip(value)
    strip(older)
    assert "_range_" not in repr(older)
    return older


@pytest.mark.parametrize("code", ("RSM_GRID_RANGE_OUTSIDE_DATA", "RSM_COMMON_GRID_INVALID"))
def test_a_range_one_queued_rsm_refuses_skips_that_rsm_and_the_queue_goes_on(qapp, tmp_path, monkeypatch, code):
    """A manual range that misses one RSM's data (or collapses on its Auto axis) refuses that RSM only: it is
    named and skipped and the others are gridded (his 1.2.26 rule)."""
    from xrd_tools.analysis.rsm_values import RSMToolPreflightRefused, prepare_rsm_tool_v2
    refusing = []

    def preflight(form, **kwargs):
        if refusing and Path(form.output_path) == refusing[0]:
            raise RSMToolPreflightRefused(code, "the K grid range 9..10 misses the data's K range 0..1")
        return prepare_rsm_tool_v2(form, **kwargs)
    page = _page(qapp, owner=rsm_owner.RSMToolOwner.v2(preflight_runner=preflight))
    label = page.run_bar.readinessLabel
    try:
        _synthetic_source(tmp_path, scans=(1, 2, 3), full=True)
        _with_source(page, tmp_path, scans="1,2,3")
        first, second, third = (Path(form.output_path) for form in page.build_forms())
        refusing.append(second)
        page.begin_run()
        _wait(page, qapp, lambda: not page.active() and "Saved" in label.full_text(), seconds=60)
        assert label.full_text().startswith(f"Saved 2 of 3 RSMs · Refused: {second.name}"), label.full_text()
        assert first.exists() and third.exists() and not second.exists()
    finally:
        _close(page, qapp)
