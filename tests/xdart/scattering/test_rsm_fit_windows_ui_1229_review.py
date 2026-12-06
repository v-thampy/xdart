"""RSM-FIT-WINDOWS-UI-1229: rows added after the freeze for defects found in self-review (not part of the frozen
oracle; HANDOFF.md in the task folder records each one).
"""
import numpy as np

from tests.xdart.scattering.test_rsm_fit_windows_1230 import (  # noqa: F401
    _batch_payloads, _provider, _type_bounds, close, qapp, settle,
)


def test_d1_the_3d_viewer_reads_a_result_again_after_showing_another(qapp, tmp_path):
    """D, self-review: a result's volume the 3D Viewer read for a Fit all, let go when the viewer showed the window's
    own result, is read again when the next Fit all shows that result; the read is never taken as already shown, which
    left the data side saying it was reading."""
    from tests.xdart.scattering.test_volume_view import _settled
    from xdart.gui.analysis.region_fit_window import RegionFitWindow

    payloads = _batch_payloads(tmp_path)
    first, second = (payload for payload, _centre in payloads[:2])
    window = RegionFitWindow(ndim=3)
    try:
        window.configure_batch(_provider(payloads), source_root=tmp_path)
        window.show_result(first.inspection.path, first)
        window.show()
        settle(qapp, window)
        for name, centre in zip("hkl", payloads[0][1]):
            _type_bounds(window.range_rows[name], (centre - 0.8, centre + 0.8))
        settle(qapp, window)
        window.view.page_tool("volume").click()
        data_view, _fit_view = window.volume_window.views
        window.fit()
        settle(qapp, window)
        for expected in (second, first, second):  # Fit all ends on the second result; Fit current shows the first
            if expected is first:
                window.fit()
            else:
                window.batch_btn.click()
            settle(qapp, window, limit=120)
            assert window.host.snapshot.key.result_identity == expected.inspection.path, window.status.text()
            _settled(data_view)
            assert data_view.projection is not None, data_view.notice.text()
            np.testing.assert_allclose(data_view.projection.values, expected.intensity)
    finally:
        close(qapp, window)
