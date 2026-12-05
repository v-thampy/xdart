"""NEXT-1212-RSM-FITTING frozen Stage B rows, page level (HANDOFF.md; frozen on da0efc715 before any src edit).

The RSM page hands its main view to the region windows (D5 page half), lists its results for the region Fit all
(B1 page half), and keeps the typed x values with its settings, shared by the lineout and region windows (T2, T3).
A new file, so the rows stay clear of the 1.2.29 page tests.
"""

from pathlib import Path

import numpy as np
import pytest

from xdart.gui.pages.services import empty_host_services
from xdart.gui.tabs.rsm.page import RSMPage
from tests.core.test_fit_sources_1230 import rsm_payload
from tests.xdart.pages.test_rsm_fit_host import catalog, dispose, settle
from tests.xdart.pages.test_rsm_page import _Status
from tests.xdart.scattering.test_rsm_fit_windows import qapp  # noqa: F401
from tests.xdart.scattering.test_rsm_fit_windows_1230 import _axes, _bounds, _volume


def _page(tmp_path, names=("one_rsm.nexus", "two_rsm.nexus"), centres=((0.6, -0.7, 0.9), (0.66, -0.64, 0.86))):
    page = RSMPage(empty_host_services(_Status()))
    page._rows['project_root'].editor.setText(str(tmp_path))
    axes = _axes((30, 32, 34))
    results = [rsm_payload(tmp_path, axes, _volume(axes, centre), name=name) for name, centre in zip(names, centres)]
    for index, result in enumerate(results):
        page._add_result(result.inspection.path, result, show=index == len(results) - 1)
    return page, axes, results


def _wait(qapp, page, window, limit=60):
    import time
    end = time.monotonic() + limit
    while (page.active() or window.active()) and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(.01)
    qapp.processEvents()
    assert not window.active()


def test_d5_the_page_hands_its_displayed_box_and_slices_to_the_region_windows_and_they_follow(qapp, tmp_path):
    from xdart.gui.tabs.rsm.display import rsm_slice_normals
    page, axes, results = _page(tmp_path)
    try:
        shown = results[-1].inspection.path
        payload, values, model = page._viewers[shown]
        page._display_ranges_changed(((-1.0, 1.2), (-1.5, 0.5), (-1.8, 1.9)))
        l_slice = next(instance for instance, normal in rsm_slice_normals(values).items() if normal == 2)
        page._step_slice(l_slice, 21)
        settle(page, qapp)
        state = model.current_snapshot.state
        for name in ('fit2d', 'fit3d'):
            page.tools.page_tool(name).click()
            settle(page, qapp)
            window = page._tool_windows[name]
            window.rows['start'].editor.setCurrentText('Main view')
            _wait(qapp, page, window)
            bounds = _bounds(window)
            dimensions = 2 if name == 'fit2d' else 3
            for axis_name, axis, (first, stop) in zip("hkl"[:dimensions], axes[:dimensions],
                                                      state.ranges[:dimensions]):
                low, high = bounds[axis_name]
                np.testing.assert_array_equal(np.flatnonzero((axis >= low) & (axis <= high)),
                                              np.arange(first, stop))
            if name == 'fit2d':
                assert int(window.rows['index'].editor.text()) == state.axis_indices[2] == 21
        page._step_slice(l_slice, 9)  # the page's view moves: a window on Main view follows
        settle(page, qapp)
        window = page._tool_windows['fit2d']
        _wait(qapp, page, window)
        assert int(window.rows['index'].editor.text()) == 9
    finally:
        dispose(page, qapp)


def test_b1_the_region_fit_all_lists_the_pages_results_from_the_shown_fit(qapp, tmp_path):
    page, _axes_, results = _page(tmp_path)
    try:
        catalog(page, qapp)
        page.tools.page_tool('fit2d').click()
        settle(page, qapp)
        window = page._tool_windows['fit2d']
        assert window.source_root == str(tmp_path)
        assert window.batch_btn.toolTip()
        window.fit_button.click()
        _wait(qapp, page, window)
        assert window.outcome is not None, window.status.text()
        assert window.batch_btn.isEnabled()
        page.browser.clear_result_selection()
        window.batch_btn.click()
        _wait(qapp, page, window, limit=120)
        outcomes = window.host.outcomes
        assert [outcome.label for outcome in outcomes] == [result.inspection.path for result in results]
        assert all(outcome.ok for outcome in outcomes), [outcome.message for outcome in outcomes]
    finally:
        dispose(page, qapp)


def test_t2_t3_typed_values_are_saved_with_the_rsm_settings_and_shared_by_the_lineout(qapp, tmp_path):
    page, _axes_, results = _page(tmp_path)
    paths = [result.inspection.path for result in results]
    restored = older = None
    try:
        page.tools.page_tool('fit2d').click()
        settle(page, qapp)
        page._tool_windows['fit2d'].host.set_typed_values('Temperature (K)', {paths[0]: 108.0, paths[1]: 140.0})
        page.tools.page_tool('lineout').click()
        settle(page, qapp)
        assert page._tool_windows['lineout'].host.typed_values() == (
            'Temperature (K)', {paths[0]: 108.0, paths[1]: 140.0})  # one store for the page's fit windows
        document = page.settings()
        assert document['fit_typed_values']['label'] == 'Temperature (K)'
        assert document['fit_typed_values']['values'] == {
            Path(paths[0]).relative_to(tmp_path).as_posix(): 108.0,
            Path(paths[1]).relative_to(tmp_path).as_posix(): 140.0,
        }
        restored = RSMPage(empty_host_services(_Status()))
        restored.apply_settings(document)
        restored._rows['project_root'].editor.setText(str(tmp_path))
        for index, result in enumerate(results):
            restored._add_result(result.inspection.path, result, show=index == 1)
        restored.tools.page_tool('fit3d').click()
        settle(restored, qapp)
        assert restored._tool_windows['fit3d'].host.typed_values() == (
            'Temperature (K)', {paths[0]: 108.0, paths[1]: 140.0})
        older = RSMPage(empty_host_services(_Status()))
        old_document = {key: value for key, value in document.items() if key != 'fit_typed_values'}
        older.apply_settings(old_document)
        assert 'fit_typed_values' not in older.settings() or older.settings()['fit_typed_values']['values'] == {}
        restored.apply_settings(old_document)
        assert restored.settings()['fit_typed_values'] == document['fit_typed_values']
    finally:
        dispose(page, qapp)
        for other in (restored, older):
            if other is not None:
                dispose(other, qapp)


def test_t2_typed_values_are_checked_before_any_field_applies_and_held_by_absolute_path(qapp, tmp_path):
    """Review 1 F3: a malformed section is refused before any field applies; a result outside Project is saved by its
    absolute path; a Project edit never hands one project's value to another project's same-named result."""
    project, other = tmp_path / "project", tmp_path / "other"
    project.mkdir()
    other.mkdir()
    page, axes, results = _page(project)
    outside = rsm_payload(other, axes, _volume(axes, (0.6, -0.7, 0.9)), name="one_rsm.nexus")  # same name, other folder
    inside, elsewhere = results[0].inspection.path, outside.inspection.path
    restored = None
    try:
        page._add_result(elsewhere, outside, show=False)
        page.tools.page_tool('fit2d').click()
        settle(page, qapp)
        host = page._tool_windows['fit2d'].host
        host.set_typed_values('Temperature (K)', {inside: 108.0, elsewhere: 300.0})
        assert page.settings()['fit_typed_values']['values'] == {"one_rsm.nexus": 108.0, elsewhere: 300.0}
        page._rows['project_root'].editor.setText(str(other))  # a Project edit re-keys nothing
        settle(page, qapp)
        assert host.typed_values() == ('Temperature (K)', {inside: 108.0, elsewhere: 300.0})
        before = page.settings()
        assert before['fit_typed_values']['values'] == {inside: 108.0, "one_rsm.nexus": 300.0}
        fields = {**before['fields'], 'project_root': str(project)}
        for bad in ({"label": "T", "values": {"one_rsm.nexus": float("nan")}},
                    {"label": "T", "values": {"../one_rsm.nexus": 1.0}},
                    {"label": 5, "values": {}},
                    {"label": "T", "values": {"one_rsm.nexus": "warm"}}):
            with pytest.raises(ValueError, match="Typed values"):
                page.apply_settings({**before, 'fields': fields, 'fit_typed_values': bad})
            assert page.settings() == before  # refused before any field applied
        without_project = {key: value for key, value in before['fields'].items() if key != 'project_root'}
        for fields in ({**without_project, 'project_root': ''}, without_project):
            without_root = {**before, 'fields': fields,
                            'fit_typed_values': {"label": "T", "values": {"one_rsm.nexus": 1.0}}}
            with pytest.raises(ValueError, match="Project"):  # a relative key needs the document's Project
                page.apply_settings(without_root)
            assert page.settings() == before
        page._rows['project_root'].editor.setText("")
        settle(page, qapp)
        saved = page.settings()
        assert saved['fit_typed_values']['values'] == {inside: 108.0, elsewhere: 300.0}
        restored = RSMPage(empty_host_services(_Status()))
        restored.apply_settings(saved)
        assert restored.settings()['fit_typed_values'] == saved['fit_typed_values']
    finally:
        dispose(page, qapp)
        if restored is not None:
            dispose(restored, qapp)


@pytest.mark.parametrize(("value", "alias"), [("warm", True), (12, True), (10**400, False)],
                         ids=["invalid-alias", "conflicting-alias", "overflow"])
def test_typed_settings_refuse_invalid_values_before_applying_fields(qapp, tmp_path, value, alias):
    page, _axes, results = _page(tmp_path)
    try:
        before = page.settings()
        name = results[0].inspection.path
        values = {name: value}
        if alias:
            values[Path(name).name] = 108
        document = {**before, "fields": {**before["fields"], "output_path": str(tmp_path / "changed")},
                    "fit_typed_values": {"label": "Temperature (K)", "values": values}}
        with pytest.raises(ValueError, match="Typed values"):
            page.apply_settings(document)
        assert page.settings() == before
    finally:
        dispose(page, qapp)


def test_typed_settings_bind_relative_project_to_the_browsed_result(qapp, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path.parent)
    page, _axes, results = _page(tmp_path)
    try:
        before = page.settings()
        path = Path(results[0].inspection.path)
        section = {"label": "Temperature (K)", "values": {path.name: 108}}
        page.apply_settings({**before, "fields": {**before["fields"], "project_root": tmp_path.name},
                             "fit_typed_values": section})
        assert page._typed_store.values() == ("Temperature (K)", {str(path): 108})
        assert page.settings()["fit_typed_values"] == section
    finally:
        dispose(page, qapp)
