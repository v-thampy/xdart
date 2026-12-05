"""CALIBRATION-HOT-PIXELS-1229 through the calibration window: the Refine and Stitch calibrant jobs it starts leave out
the calibrant scan's hot and dead pixels with Stitch's defaults (the maintainer, 2026-12-05: "Preview and
refinement"), and the window names them, as Stitch's page does."""
from threading import Event

import numpy as np
from pyqtgraph.Qt import QtWidgets

from xdart.gui.tabs.calibration.dialog import _run_job, fit_summary_text
from xdart.gui.tabs.calibration.fit_windows import CalibrationFitWindow, calibration_fit_text
from xdart.gui.tools.correction_values import hot_pixel_text
from tests.core.test_calibrant_hot_pixels import _stick
from tests.core.test_stitch_autocalibration import ROW_ANGLES, five_parameter_seed, ring_scan


def test_the_windows_refine_and_preview_jobs_leave_out_and_name_the_scans_hot_pixels(tmp_path):
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    spec = ring_scan(tmp_path / 'scan')
    stuck = _stick(tmp_path / 'scan')
    pixels = np.argwhere(stuck).tolist()  # [row, column]; the window names (x, y) = (column, row)
    named = hot_pixel_text(sorted((column, row) for row, column in pixels))
    fit = _run_job(('refine', (spec, five_parameter_seed(ROW_ANGLES), {'max_frames': 12})), Event(),
                   lambda *_: True)
    assert (fit.asset['provenance']['automatic_refinement'].get('bad_pixels') or {}).get('pixels') == pixels
    assert f'hot or dead pixels masked {named}' in calibration_fit_text(fit, 'refine')
    assert f'Hot or dead pixels masked in every frame {named}' in fit_summary_text(fit)
    preview = _run_job(('stitch_preview', (fit, spec, dict(mask=None, conditioning=None, saturation=None))),
                       Event(), lambda *_: True)
    assert (preview.provenance['calibrant_preview'].get('bad_pixels') or {}).get('pixels') == pixels
    window = CalibrationFitWindow()
    try:
        window.show_preview(preview)
        assert f'hot or dead pixels masked {named}' in window.pattern_view.status.text()
        assert 'hot and dead pixels' in window.pattern_view.page_tool('preview').toolTip()
    finally:
        window.close()
