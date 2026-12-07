"""RSM-RANGES-FROM-VIEW-1229 frozen page rows (frozen before any src edit; each row run on the parent at freeze). The
shared owners', region windows' and 1-D windows' rows are in tests/xdart/scattering/test_ranges_from_view_1229.py.

The maintainer: "the same should apply in the main rsm window as well"; "it shouldn't slow things down too much"; "a
follow view switch sounds good. on by default on rsm page"; his pick "Not saved". Int's and Stitch's main pages show
no switch, and a zoom there sets nothing.
"""
import numpy as np

from tests.xdart.pages.test_rsm_fit_host import dispose, settle
from tests.xdart.pages.test_rsm_fit_tools_1230 import _page, _wait
from tests.xdart.scattering.test_ranges_from_view_1229 import (
    _bounds, _click, _image_parts, _inside, _notches, _point, _quiet, _until, qapp,  # noqa: F401
)
from xrd_tools.session.display_logic import PanelKey, PanelRole


def _shown_page(qapp, tmp_path, monkeypatch):
    """The RSM page with two results, the last shown, laid out on screen; its redraws counted."""
    tmp_path.mkdir(parents=True, exist_ok=True)  # the results' folder must exist
    page, axes, results = _page(tmp_path)
    page.resize(1700, 1200)
    page.show()
    settle(page, qapp)
    _payload, values, model = page._viewers[results[-1].inspection.path]
    redraws = []
    draw = page.view.reconcile_keyed
    monkeypatch.setattr(page.view, "reconcile_keyed", lambda state: (redraws.append(state), draw(state))[1])
    _until(qapp, lambda: _image_parts(page.view, _key(values, 2))[1].sceneBoundingRect().width() > 50)
    _quiet(qapp, 0.3)
    return page, axes, values, model, redraws


def _key(values, normal):
    """The slice panel along ``normal`` (2: the hk map), or with ``normal`` None the h curve."""
    from xdart.gui.tabs.rsm.display import rsm_slice_normals
    if normal is None:
        from xrd_tools.session.rsm_viewer_model import rsm_viewer_layout
        keys = [key for row in rsm_viewer_layout(values.coordinate_frame) for key in row]
        return keys[3]
    instance = next(name for name, axis in rsm_slice_normals(values).items() if axis == normal)
    return PanelKey(PanelRole.SLICE_2D, instance)


def _ranges(model, values):
    state = model.current_snapshot.state
    return tuple(state.ranges) if state.ranges else tuple((0, size) for size in values.shape)


def _expected(axis, shown):
    inside = np.flatnonzero((axis >= shown[0]) & (axis <= shown[1]))
    return int(inside[0]), int(inside[-1]) + 1


def test_p1_the_rsm_page_offers_follow_view_on_and_a_new_page_starts_on_again(qapp, tmp_path, monkeypatch):
    page, *_rest = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        switch = page.view.follow_view
        assert switch.isVisible() and switch.isChecked() and switch.toolTip()
        switch.setChecked(False)
    finally:
        dispose(page, qapp)
    again, *_rest = _shown_page(qapp, tmp_path / "again", monkeypatch)
    try:
        assert again.view.follow_view.isChecked(), "not saved: each page starts on"
    finally:
        dispose(again, qapp)


def test_p2_a_settled_map_zoom_sets_its_two_ranges_in_one_redraw_and_leaves_the_third(qapp, tmp_path, monkeypatch):
    page, axes, values, model, redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        assert page.view.follow_view.isChecked()
        before = _ranges(model, values)
        widget, box = _image_parts(page.view, _key(values, 2))
        _notches(widget, _point(widget, box, (0.45, 0.55)), count=3)
        shown = box.viewRange()
        assert not redraws, "nothing redraws per wheel step"
        assert _until(qapp, lambda: _ranges(model, values) != before)
        settle(page, qapp)
        _quiet(qapp)
        after = _ranges(model, values)
        assert after[0] == _expected(axes[0], shown[0]) and after[1] == _expected(axes[1], shown[1]), (after, shown)
        assert after[2] == before[2], "the third coordinate's range is unchanged"
        assert len(redraws) == 1, "one re-average and redraw per settled gesture"
    finally:
        dispose(page, qapp)


def test_p3_a_zoom_inside_the_same_bins_changes_nothing(qapp, tmp_path, monkeypatch):
    page, axes, values, model, redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        before = _ranges(model, values)
        widget, box = _image_parts(page.view, _key(values, 2))
        _notches(widget, _point(widget, box), count=1, angle=8)  # two per cent: no bin centre leaves the view
        _quiet(qapp)
        settle(page, qapp)
        assert _ranges(model, values) == before and not redraws
    finally:
        dispose(page, qapp)


def test_p4_switched_off_a_zoom_changes_only_the_view(qapp, tmp_path, monkeypatch):
    page, axes, values, model, redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        page.view.follow_view.setChecked(False)
        before = _ranges(model, values)
        widget, box = _image_parts(page.view, _key(values, 2))
        _notches(widget, _point(widget, box, (0.45, 0.55)), count=3)
        _quiet(qapp)
        settle(page, qapp)
        assert _ranges(model, values) == before and not redraws
    finally:
        dispose(page, qapp)


def test_p5_view_all_on_a_map_sets_its_two_axes_to_the_whole_data_and_leaves_the_third(qapp, tmp_path, monkeypatch):
    page, axes, values, model, redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        bound = float(axes[2][20])
        page._display_ranges_changed(((-1.0, 1.2), (-1.5, 0.5), (-1.8, bound)))
        settle(page, qapp)
        before = _ranges(model, values)
        widget, box = _image_parts(page.view, _key(values, 2))
        _click(widget, _point(widget, box))
        assert _until(qapp, lambda: _ranges(model, values) != before)
        settle(page, qapp)
        after = _ranges(model, values)
        assert after[:2] == ((0, values.shape[0]), (0, values.shape[1])), after
        assert after[2] == before[2]
    finally:
        dispose(page, qapp)


def test_p6_a_settled_zoom_on_the_h_curve_sets_h_only(qapp, tmp_path, monkeypatch):
    page, axes, values, model, redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        before = _ranges(model, values)
        plot = page.view.keyed_panel(_key(values, None)).plot
        box = plot.getViewBox()
        _notches(plot, _point(plot, box, (0.55, 0.5)), count=3)
        shown = box.viewRange()[0]
        assert _until(qapp, lambda: _ranges(model, values) != before)
        settle(page, qapp)
        after = _ranges(model, values)
        assert after[0] == _expected(axes[0], shown) and after[1:] == before[1:], (after, shown)
    finally:
        dispose(page, qapp)


def test_p7_a_typed_range_and_a_slider_release_redraw_once_and_report_no_gesture(qapp, tmp_path, monkeypatch):
    page, axes, values, model, redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        assert page.view.follow_view.isChecked()
        reports = []
        page.view.keyedViewSettled.connect(lambda key, spans: reports.append(key))
        control = page.view.coordinate_ranges[0]
        low, high = float(axes[0][6]), float(axes[0][21])
        for editor, text in zip(control.editors, (f"{low:.3f}", f"{high:.3f}"), strict=True):
            editor.selectAll()
            editor.insert(text)  # a user's edit: the row commits edits, never a program's setText
            editor.editingFinished.emit()
        settle(page, qapp)
        typed, texts = _ranges(model, values)[0], [editor.text() for editor in control.editors]
        inside = _inside(axes[0], float(f"{low:.3f}"), float(f"{high:.3f}"))
        assert typed == (int(inside[0]), int(inside[-1]) + 1), "the typed range sets its bins"
        _quiet(qapp)
        settle(page, qapp)
        assert not reports, "the view following a typed range is no gesture"
        assert _ranges(model, values)[0] == typed and [editor.text() for editor in control.editors] == texts, \
            "no feedback: the typed range stays as the page set it"
        count = len(redraws)
        control.slider.setValues(float(axes[0][3]), float(axes[0][24]))  # a released handle: one range change
        settle(page, qapp)
        _quiet(qapp)
        assert not reports and len(redraws) == count + 1, "one redraw for the release, and no feedback"
    finally:
        dispose(page, qapp)


def test_typing_a_page_range_moves_the_unlinked_curve_without_feedback(qapp, tmp_path, monkeypatch):
    page, axes, values, model, _redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        page._share_axis = False
        page._redraw()
        settle(page, qapp)
        curve = page.view.keyed_panel(_key(values, None)).plot.getViewBox()
        axis = axes[0]
        curve.setXRange(float(axis[1]), float(axis[4]), padding=0)
        control = page.view.coordinate_ranges[0]
        for editor, value in zip(control.editors, (axis[7], axis[20]), strict=True):
            editor.selectAll()
            editor.insert(f"{value:.3f}")
            editor.editingFinished.emit()
        settle(page, qapp)
        first, stop = _ranges(model, values)[0]
        assert 6 <= first <= 8 and 19 <= stop <= 22, "the range control selected a different part of the trace"
        _quiet(qapp)
        low, high = curve.viewRange()[0]
        assert low <= axis[first] < axis[stop - 1] <= high, "the unlinked curve follows the same typed bins"
        assert axis[first - 2] < low and high < axis[stop + 1], "the curve zooms to the typed part of the trace"
        assert _ranges(model, values)[0] == (first, stop)
    finally:
        dispose(page, qapp)


def test_p8_a_page_zoom_moves_a_main_view_windows_box_and_its_fit_stays_with_the_note(qapp, tmp_path, monkeypatch):
    page, axes, values, model, redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        page.tools.page_tool("fit2d").click()
        settle(page, qapp)
        window = page._tool_windows["fit2d"]
        _wait(qapp, page, window)
        assert window.rows["start"].current_value() == "Main view"
        window.fit_button.click()
        _wait(qapp, page, window)
        outcome, before = window.outcome, _bounds(window)
        assert outcome is not None, window.status.text()
        widget, box = _image_parts(page.view, _key(values, 2))
        _notches(widget, _point(widget, box, (0.45, 0.55)), count=3)
        shown = box.viewRange()
        assert _until(qapp, lambda: _bounds(window) != before)
        _wait(qapp, page, window)
        after = _bounds(window)
        for name, axis, span in zip("hk", axes, shown):
            np.testing.assert_array_equal(_inside(axis, *after[name]), np.arange(*_expected(axis, span)))
        assert after["l"] == before["l"]
        assert window.outcome is outcome, "the page's zoom keeps the window's fit until Fit current"
        assert "Next fit:" in window.status.text(), window.status.text()
        window.fit_button.click()
        _wait(qapp, page, window)
        assert window.outcome is not outcome and "Next fit:" not in window.status.text()
    finally:
        dispose(page, qapp)


def test_follow_zoom_preserves_the_single_plane_the_page_actually_drew(qapp, tmp_path, monkeypatch):
    page, _axes, values, model, _redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        key = _key(values, 2)
        index = model.current_snapshot.state.axis_indices[2]
        page._step_slice(key.instance, index)
        settle(page, qapp)
        assert not model.current_snapshot.state.projection
        before = _ranges(model, values)
        widget, box = _image_parts(page.view, key)
        previous_x = tuple(box.viewRange()[0])
        _notches(widget, _point(widget, box), count=3)
        assert not np.allclose(previous_x, box.viewRange()[0]), "the wheel moved the drawn plane"
        assert _until(qapp, lambda: _ranges(model, values) != before), "Follow commits the visible range"
        assert not model.current_snapshot.state.projection, "zooming a drawn plane does not average it"
        assert model.current_snapshot.state.axis_indices[2] == index
    finally:
        dispose(page, qapp)


def test_pending_follow_zoom_is_discarded_when_another_result_is_drawn(qapp, tmp_path, monkeypatch):
    page, _axes, values, _model, redraws = _shown_page(qapp, tmp_path, monkeypatch)
    try:
        key = _key(values, 2)
        widget, box = _image_parts(page.view, key)
        before = tuple(box.viewRange()[0])
        _notches(widget, _point(widget, box), count=3)
        assert not np.allclose(before, box.viewRange()[0])
        path = next(path for path in page._results if path != page._shown_path)
        page._show(path, page._results[path])
        settle(page, qapp)
        _payload, new_values, new_model = page._viewers[path]
        ranges = _ranges(new_model, new_values)
        count = len(redraws)
        _quiet(qapp)
        assert len(redraws) == count and _ranges(new_model, new_values) == ranges, "the old zoom never redraws the new result"
        widget, box = _image_parts(page.view, _key(new_values, 2))
        _notches(widget, _point(widget, box), count=3)
        assert _until(qapp, lambda: _ranges(new_model, new_values) != ranges), "the new result still follows its own zoom"
    finally:
        dispose(page, qapp)


def test_p9_guard_int_and_stitch_main_pages_show_no_switch_and_a_zoom_reports_nothing(qapp, tmp_path):
    from tests.xdart.scattering.test_fit_tools_preservation import _close_page, _page as _int_page
    from tests.xdart.scattering.test_phase_reference_overlays import _stitch
    from xdart.gui.tabs.scattering.scientific_view import ScientificView

    def check(page, views):
        reports = []
        for view in views:
            switch = getattr(view, "follow_view", None)
            assert switch is None or switch.isHidden(), "no host offered it"
            signal = getattr(view, "keyedViewSettled", None)
            if signal is not None:
                signal.connect(lambda key, spans: reports.append(key))
        for view in views:
            if view.isVisible():
                box = view.curve.getViewBox()
                _notches(view.curve, _point(view.curve, box), count=3)
        _quiet(qapp)
        assert not reports

    page = _int_page()
    try:
        page.resize(1400, 1000)
        page.show()
        qapp.processEvents()
        check(page, page.findChildren(ScientificView))
    finally:
        _close_page(page, qapp)
    with _stitch(qapp, tmp_path / "stitch") as (stitch, view, _payload):
        stitch.resize(1400, 1000)
        stitch.show()
        qapp.processEvents()
        check(stitch, [view])
