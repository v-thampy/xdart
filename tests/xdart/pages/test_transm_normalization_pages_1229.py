"""NORMALIZATION-TRANSM-1229 on the pages: the one Normalization row group (``normalization_values``, both pages'
owner) names the transmission column for the two foil choices, so RSM's default (Foil transmission × exposure on
foil status) divides a scan that records transm by it with no change of setting, and Stitch's foil choices do the
same. Preview names which scans took transm and which their foil codes; the Foil and Foil abs rows and help say they
apply only to scans without transm. Synthetic fixtures; every value is invented."""
from __future__ import annotations

import pytest

from xdart.gui.pages.services import empty_host_services
from xdart.gui.tabs.scattering.controls_inventory import THRESHOLD_ENABLED
from xdart.gui.tabs.stitch.page import StitchPage
from xrd_tools.analysis.module_transaction import MetadataColumnSelector
from tests.xdart.pages.test_stitch_page import _Status, qapp  # noqa: F401
from tests.xdart.pages.test_stitch_page import _wait as _stitch_wait
from tests.xdart.pages.test_stitch_page_options import _close as _stitch_close

TRANSM = MetadataColumnSelector("transm", 0)
LENGTHS = "1.06, 3.04, 4.65, 9.5"


def test_the_normalization_rows_name_the_transmission_column_for_the_foil_choices():
    from xdart.gui.tools.normalization_values import (
        FOIL_EXPOSURE, MONITOR, MONITOR_FOIL, NONE, TIPS, normalization_selection)
    exposure = normalization_selection(FOIL_EXPOSURE, foil="foil status", exposure="Seconds", lengths=LENGTHS)
    monitor = normalization_selection(MONITOR_FOIL, monitor="I0", foil="foil status", lengths=LENGTHS)
    assert exposure.transmission == monitor.transmission == "transm"
    assert normalization_selection(MONITOR, monitor="I0").transmission is None
    assert normalization_selection(NONE).transmission is None
    assert normalization_selection(MONITOR, monitor="transm").monitor == "transm"  # Monitor alone may divide by it
    for choice, columns in ((FOIL_EXPOSURE, dict(foil="transm", exposure="Seconds")),
                            (FOIL_EXPOSURE, dict(foil="foil status", exposure="transm")),
                            (MONITOR_FOIL, dict(monitor="transm", foil="foil status"))):
        with pytest.raises(ValueError, match="transm"):  # under a foil choice transm is each frame's transmission
            normalization_selection(choice, lengths=LENGTHS, **columns)
    assert "transm" in TIPS["normalization"]
    for key in ("foil_column", "foil_lengths"):
        assert "transm" in TIPS[key] and "only" in TIPS[key], key


def _rsm_scan(number, mu, transm):
    """The RSM page tests' synthetic scan (``_spec_scan``), recording transm when given (foil status 101 and 110)."""
    names = "eta  Seconds  Seconds  foil status" + ("  transm" if transm else "")
    rows = (f"{number - 1}.0 1 10 101" + (f" {transm[0]!r}" if transm else ""),
            f"{number}.0 2 20 110" + (f" {transm[1]!r}" if transm else ""))
    return (f"#S {number} ascan eta {number - 1} {number} 1 1\n#D Mon Jan 15 10:30:00 2024\n"
            f"#P0 13000.007 {mu} 20 30 40 50\n#G3 1 0 0 0 1 0 0 0 1\n#N {5 if transm else 4}\n#L {names}\n"
            + "\n".join(rows) + "\n")


def test_the_rsm_pages_default_divides_a_transm_scan_by_it_and_names_it(qapp, tmp_path):  # noqa: F811
    """His December calibration's shape, invented: scan 1 records transm, scan 2 only its foil codes; one RSM of both,
    on the page's default Normalization (Foil transmission × exposure, foil status, Seconds), no setting changed."""
    import numpy as np
    from tests.core.test_beam_normalization import foil_to_factor
    from tests.xdart.pages.test_rsm_page import _close, _page, _spec_file, _synthetic_source, _wait
    from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2

    qt = qapp
    _synthetic_source(tmp_path)
    _spec_file(tmp_path / "source" / "RSM_synth", [_rsm_scan(1, 10, (0.5, 0.125)), _rsm_scan(2, 11, None)])
    page = _page(qt)
    try:
        page.set_field("project_root", str(tmp_path))
        page.set_field("geometry_path", "calibration/rsm_canonical.json")
        page.set_sources([str(tmp_path / "source" / "RSM_synth")])
        page.set_field("scan", "[1-2]")
        page.set_field("image_dir", "source/images")
        page.set_field("adv_dtype", "uint16")
        page.set_field("offset", "0")
        page._threshold_edited(THRESHOLD_ENABLED, False)
        page.set_field("hot_pixels", "Off")
        page.set_field("dead_pixels", "Off")
        page.resolve_source()
        form = page.build_form()
        first, second = prepare_rsm_tool_v2(form).request.preflight.members
        assert [item.normalization_divisor for item in first.contributions] == [0.5 * 1.0, 0.125 * 2.0]
        codes = foil_to_factor(np.array([101.0, 110.0]), (1.06, 3.04, 4.65, 9.5))
        assert [item.normalization_divisor for item in second.contributions] == [codes[0] * 1.0, codes[1] * 2.0]
        assert form.normalization.transmission_selector == TRANSM
        page.begin_preview()
        _wait(page, qt, lambda: "Preview ready" in page.run_bar.readinessLabel.full_text())
        assert ("Transmission from transm: member 1; from the foil codes in foil status: member 2"
                in page.preview_text.toPlainText())
        assert "transm" in page.run_bar.readinessLabel.full_text()
    finally:
        _close(page, qt)


def test_the_stitch_pages_foil_choice_divides_transm_scans_by_it_and_names_them(qapp, tmp_path):  # noqa: F811
    from tests.core.test_transm_normalization_1229 import _transm_form
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(_transm_form(tmp_path, "multigeometry", scans="[1,2,3]"))
        for key, value in (("normalization", "Foil transmission × exposure"), ("foil_column", "foil status"),
                           ("exposure_column", "Seconds"), ("foil_lengths", LENGTHS)):
            page.set_field(key, value)
        page.begin_preview()
        _stitch_wait(page, qapp)
        assert ("Transmission from transm: scan 1, scan 2; from the foil codes in foil status: scan 3"
                in page.preview_text.toPlainText())
        assert "transm" in page.run_bar.readinessLabel.full_text()
        assert page.build_form().foil_normalization.transmission_selector == TRANSM
    finally:
        page.preview_dialog.close()
        _stitch_close(page, qapp)


def test_help_says_a_scan_recording_transm_uses_it_and_the_foil_rows_apply_only_to_scans_without():
    from xrd_tools.help_topics import get_topic
    text = " ".join(get_topic("corrections.existing").text.split())
    assert "records transm" in text and "only to scans without" in text
