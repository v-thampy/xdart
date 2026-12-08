"""Regressions for region fit request and volume identity."""

import weakref
from pathlib import Path

from tests.core.test_fit_sources_1230 import rsm_payload
from tests.xdart.scattering.test_rsm_3d_region_window_1229 import _gl, _keys, _start_held_fit
from tests.xdart.scattering.test_rsm_fit_windows_1230 import _provider, _volume, close, settle
from tests.xdart.scattering.test_ranges_from_view_1229 import _region_window, qapp


def test_refused_box_names_its_own_result_after_a_batch_shows_another(qapp, tmp_path):
    window, axes, current = _region_window(qapp, tmp_path, 3)
    try:
        last = rsm_payload(tmp_path, axes, _volume(axes, (0.2, -0.3, 0.4)), name="last_rsm.nexus")
        window.configure_batch(_provider([(current, None), (last, None)]), source_root=tmp_path)
        settle(qapp, window)
        window.batch_btn.click()
        settle(qapp, window)
        assert window.host.shown_snapshot.key.result_identity == last.inspection.path
        assert window.view.title.text() == Path(last.inspection.path).name

        _keys(window.range_rows["h"].editors[0], str(float(axes[0][-1]) + 1.0))
        settle(qapp, window)
        assert window.status.text().startswith("FIT_REGION_BOUNDS_INVALID"), window.status.text()
        assert window.view.title.text() == Path(current.inspection.path).name
    finally:
        close(qapp, window)


def test_invalid_box_labels_the_fitted_frame_even_when_its_bins_match(qapp, tmp_path, monkeypatch):
    _gl(monkeypatch)
    window, axes, _current = _region_window(qapp, tmp_path, 3)
    try:
        window.fit_button.click()
        settle(qapp, window)
        outcome = window.outcome
        assert outcome is not None, window.status.text()
        data = window.comparison.view
        assert "the box in the rows" in data.title.text()

        _keys(window.range_rows["h"].editors[0], str(float(axes[0][-1]) + 1.0))
        settle(qapp, window)
        assert window.outcome is outcome
        assert "the fitted box" in data.title.text()

        _keys(window.range_rows["h"].editors[0], str(float(axes[0][0])))
        settle(qapp, window)
        assert "the box in the rows" in data.title.text()
    finally:
        close(qapp, window)


def test_replacing_the_result_drops_the_retired_volume_comparison(qapp, tmp_path, monkeypatch):
    _gl(monkeypatch)
    window, axes, _current = _region_window(qapp, tmp_path, 3)
    try:
        window.fit_button.click()
        settle(qapp, window)
        data, model = window.comparison.views
        old_data = weakref.ref(data.projection)
        old_model = weakref.ref(model.projection)
        replacement = rsm_payload(tmp_path, axes, _volume(axes, (0.2, -0.3, 0.4)), name="next_rsm.nexus")

        window.show_result(replacement.inspection.path, replacement)
        settle(qapp, window)
        assert model.projection is None and "next_rsm.nexus" in data.title.text()
        assert old_data() is None and old_model() is None, "the old fit no longer owns a full source volume"
    finally:
        close(qapp, window)


def test_fit_current_does_not_replace_the_request_while_its_stop_is_active(qapp, tmp_path):
    window, _axes, _current = _region_window(qapp, tmp_path, 2)
    gate = None
    try:
        gate = _start_held_fit(qapp, window)
        request = window.host.owner.wanted
        window.fit()
        assert window.host.owner.wanted is request
        window.batch_btn.click()
        assert not window.host.computing
    finally:
        if gate is not None:
            gate.set()
        close(qapp, window)
