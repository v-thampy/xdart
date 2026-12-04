"""NEXT-1217-EIGER-SOURCES in the RSM page. Maintainer, 2026-11-20: "with scan 2 i get this" (Preview refused:
RSM_MEMBER_IDENTITY_MISMATCH), his picks "Read shape from file (Recommended)" and "Source card flags imageless scans",
and "the Advanced Rows/columns should update as well when the image source changes". A SPEC + Eiger member takes the
Eiger's own frame shape and the Advanced Rows/Columns follow it; a real mismatch with the calibration still refuses;
the Source card names a scan without images. Real page, real resolver and Preview, synthetic DECTRIS masters."""
from pathlib import Path
import time

import h5py
import numpy as np
import pytest
from pyqtgraph.Qt import QtWidgets

from tests.core.test_container_descriptor import _vendor_eiger_master
from xdart.gui.tabs.scattering.controls_inventory import THRESHOLD_ENABLED
from tests.xdart.pages.test_rsm_page import (
    _canonical_partner, _close, _page, _spec_file, _spec_scan, _wait,
)
from tests.xdart.scattering.test_lt_data_format import _choose


@pytest.fixture
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _eiger_source(root, shape):
    """Three SPEC scans; scans 1 and 2 have DECTRIS masters named as the detector names them (zero padded), scan 3
    none. The calibration is the canonical partner (a 195 x 487 detector)."""
    _canonical_partner(root)
    images = root / "source" / "images"
    images.mkdir(parents=True)
    _spec_file(root / "source" / "RSM_synth", [_spec_scan(scan, 9 + scan) for scan in (1, 2, 3)])
    for scan in (1, 2):
        _vendor_eiger_master(images / f"RSM_synth_scan{scan:03d}_master.h5",
                             [images / f"RSM_synth_scan{scan:03d}_data_000001.h5"],
                             per_seg=(2, *shape), chunks=(1, *shape))


def _on_source(page, qapp, root, scans, *, rows=None):
    _choose(qapp, page._rows["data_format"], "spec_container")
    page.set_field("project_root", str(root))
    page.set_field("geometry_path", "calibration/rsm_canonical.json")
    page.set_sources([str(root / "source" / "RSM_synth")])
    page.set_field("image_dir", "source/images")
    page.set_field("normalization", "None")
    page.set_field("offset", "0")
    page._threshold_edited(THRESHOLD_ENABLED, False)
    page.set_field("hot_pixels", "Off")  # no hot- or dead-pixel mask, as All-frame hot blank was
    page.set_field("dead_pixels", "Off")
    if rows is not None:  # Rows/Columns left from another detector
        page.set_field("adv_rows", str(rows[0])); page.set_field("adv_columns", str(rows[1]))
    if scans == "all":
        page.set_field("scan_mode", "All Scans")
    else:
        page.set_field("scan", scans)


def _preview(page, qapp, seconds=60.0):
    page.begin_preview()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        qapp.processEvents(); page._poll()
        text = page.run_bar.readinessLabel.full_text()
        if "Preview ready" in text or "refused" in text.lower():
            return text
        time.sleep(0.005)
    raise AssertionError(page.run_bar.readinessLabel.full_text())


def test_a_spec_eiger_member_takes_the_eigers_shape_and_rows_columns_follow(qapp, tmp_path):
    _eiger_source(tmp_path, (195, 487))  # the calibrated detector's shape
    page = _page(qapp)
    try:
        _on_source(page, qapp, tmp_path, "2", rows=(4, 5))
        groups, _skipped = page.resolve_source()
        assert [member.detector_shape for group in groups for member in group] == [(195, 487)]
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("195", "487")
        assert "Preview ready" in _preview(page, qapp)
    finally:
        _close(page, qapp)


def test_an_eiger_that_differs_from_the_calibration_still_refuses(qapp, tmp_path):
    _eiger_source(tmp_path, (4, 5))  # Rows/Columns keep the preset's 195 x 487, the calibration's shape
    page = _page(qapp)
    try:
        _on_source(page, qapp, tmp_path, "2")
        refusal = _preview(page, qapp)
        assert "RSM_MEMBER_IDENTITY_MISMATCH" in refusal and "4×5" in refusal and "195×487" in refusal, refusal
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("4", "5")
    finally:
        _close(page, qapp)


@pytest.mark.parametrize("scans, missing_ub", [("3", False), ("all", False), ("all", True)])
def test_the_source_card_names_a_scan_without_images(qapp, tmp_path, scans, missing_ub):
    _eiger_source(tmp_path, (195, 487))
    if missing_ub:
        spec = tmp_path / "source" / "RSM_synth"
        spec.write_text(spec.read_text(encoding="utf-8").replace("#G3 1 0 0 0 1 0 0 0 1\n", ""), encoding="utf-8",
                        newline="\n")
    page = _page(qapp)
    try:
        _on_source(page, qapp, tmp_path, scans)
        groups, skipped = page.resolve_source()
        assert [key for _path, key, _why in skipped] == ["3.1"]
        assert len(groups) == (0 if scans == "3" else 2)
        header = page._headers["source"]
        assert not header.ready and "no images" in header.text and "scan 3" in header.text, header
        assert "RSM_synth_scan3_" in header.detail
        if missing_ub:
            assert "Scans 1 and 2 record no UB matrix" in header.detail
        assert page.controls.source_card.status.text() == header.text
    finally:
        _close(page, qapp)


def test_rows_columns_still_drive_a_raw_free_tiff_source(qapp, tmp_path):
    """Images without their own container (the synthetic TIFFs here) keep the Advanced Rows/Columns as before."""
    import tifffile
    _canonical_partner(tmp_path)
    images = tmp_path / "source" / "images"
    images.mkdir(parents=True)
    _spec_file(tmp_path / "source" / "RSM_synth", [_spec_scan(1, 10)])
    for label in range(2):
        tifffile.imwrite(images / f"RSM_synth_scan1_{label:04d}.tif", np.zeros((4, 5), dtype=np.uint16))
    page = _page(qapp)
    try:
        _on_source(page, qapp, tmp_path, "1")
        groups, _skipped = page.resolve_source()
        assert [member.detector_shape for group in groups for member in group] == [(195, 487)]
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("195", "487")
    finally:
        _close(page, qapp)


def test_a_queued_run_finds_its_outputs_however_the_save_path_is_spelled(qapp, tmp_path):
    """Maintainer, 2026-11-20, at the beamline: "when I try to process all scans in a spec file, I get the error that
    "the output changed while the scans were found. Run again." Running again just gives the same error". The form
    keeps its output normalized (on Windows normcase lowers it and turns / into \\) while the queue check kept the
    Save Path's spelling, so the lookup never matched. A Save Path spelled with '..' differs the same way anywhere."""
    _eiger_source(tmp_path, (195, 487))
    (tmp_path / "sub").mkdir()
    page = _page(qapp)
    try:
        _on_source(page, qapp, tmp_path, "1,2")
        page.set_field("output_path", str(tmp_path / "sub" / ".." / "Out"))
        page.begin_run()
        deadline = time.monotonic() + 120
        while page.active() and time.monotonic() < deadline:
            qapp.processEvents(); page._poll(); time.sleep(0.005)
        text = page.run_bar.readinessLabel.full_text()
        assert "Run again" not in text, text
        assert len(list((tmp_path / "Out").glob("*_rsm.nexus"))) == 2, text
    finally:
        _close(page, qapp)


def test_a_queued_run_checks_the_actual_normalized_output_at_its_turn(qapp, tmp_path):
    """RSM 2's own preflight checks its output at the normalized path (a Save Path spelled through ``absent/..``)
    and refuses the operator's file there, untouched; RSM 1 is gridded, and the queue names RSM 2
    (SKIP-REFUSED-SCANS-1224; before, the early check refused the whole Run)."""
    _eiger_source(tmp_path, (195, 487))
    page = _page(qapp)
    try:
        _on_source(page, qapp, tmp_path, "1,2")
        page.set_field("output_path", str(tmp_path / "absent" / ".." / "Out"))
        page.resolve_source()
        first, second = (Path(form.output_path) for form in page.build_forms())
        second.parent.mkdir()
        second.write_bytes(b"operator data")
        page.begin_run()
        _wait(page, qapp, lambda: not page.active(), seconds=120)
        shown = page.run_bar.readinessLabel.full_text()
        assert first.exists(), shown
        assert shown.startswith(f"Saved 1 of 2 RSMs · Refused: {second.name}: OUTPUT_NOT_PREVIOUS_ANALYSIS: "), shown
        assert second.read_bytes() == b"operator data"
    finally:
        _close(page, qapp)


def test_run_resolves_new_container_shape_before_applying_chunk_cap(qapp, tmp_path):
    _eiger_source(tmp_path, (195, 487))
    page = _page(qapp)
    try:
        _on_source(page, qapp, tmp_path, "2", rows=(2048, 2048))
        page.set_field("adv_max_chunk_mib", "32")
        assert page.run_bar.startButton.isEnabled(), page.run_bar.readinessLabel.full_text()
        page.run_bar.startButton.click()
        _wait(page, qapp, lambda: not page.active(), seconds=120)
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("195", "487")
        assert len(page.browser.listed_results()) == 1, page.run_bar.readinessLabel.full_text()
    finally:
        _close(page, qapp)


def test_switching_spec_format_resolves_the_newly_enabled_entry_before_run(qapp, tmp_path):
    _canonical_partner(tmp_path)
    images = tmp_path / "source" / "images"
    images.mkdir(parents=True)
    _spec_file(tmp_path / "source" / "RSM_synth", [_spec_scan(2, 11)])
    with h5py.File(images / "RSM_synth_scan002_master.h5", "w") as handle:
        for name, shape in (("entry", (1024, 1024)), ("experiment", (195, 487))):
            entry = handle.create_group(name)
            entry.attrs["NX_class"] = "NXentry"
            entry.create_dataset("data/data", shape=(2, *shape), dtype=np.uint16, fillvalue=1)
    page = _page(qapp)
    try:
        _on_source(page, qapp, tmp_path, "2")
        page.set_field("nexus_entry", "experiment")
        _choose(qapp, page._rows["data_format"], "spec_series")
        page.resolve_source()
        page.set_field("adv_max_chunk_mib", "32")
        assert not page.run_bar.startButton.isEnabled()
        _choose(qapp, page._rows["data_format"], "spec_container")
        assert page.run_bar.startButton.isEnabled(), page.run_bar.readinessLabel.full_text()
        page.run_bar.startButton.click()
        _wait(page, qapp, lambda: not page.active(), seconds=120)
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("195", "487")
        assert len(page.browser.listed_results()) == 1, page.run_bar.readinessLabel.full_text()
    finally:
        _close(page, qapp)


def _pilatus_raw_source(root, *, partner):
    """Maintainer, 2026-11-27, at the beamline: scan 1's Pilatus 100K frames as headerless int32 RAW (195 x 487) and
    the calibration window's quarter-turned Pilatus 100K calibration: its pyFAI file alone (the partner not saved
    yet) or with its xrayutilities partner."""
    import json
    from tests.core.test_turned_detector import _pair, _rough
    from xrd_tools.core.geometry.diffractometer import ImageOrientation
    images = root / "source" / "images"
    images.mkdir(parents=True, exist_ok=True)
    _spec_file(root / "source" / "RSM_synth", [_spec_scan(1, 10)])
    for label in range(2):
        np.zeros((195, 487), dtype="<i4").tofile(images / f"RSM_synth_scan1_{label:04d}.raw")
    folder = root / "calibration"
    folder.mkdir(exist_ok=True)
    turned = ImageOrientation(rotation=90)
    if partner:
        _pair(folder, "Pilatus100k", turned)
    else:
        (folder / "cal.json").write_text(json.dumps(_rough("Pilatus100k", turned)), encoding="utf-8")
    return "calibration/cal.json"


def _on_raw_source(page, qapp, root, calibration):
    _choose(qapp, page._rows["data_format"], "spec_series")
    page.set_field("project_root", str(root))
    page.set_field("geometry_path", calibration)
    page.set_sources([str(root / "source" / "RSM_synth")])
    page.set_field("image_dir", "source/images")
    page.set_field("normalization", "None")
    page.set_field("offset", "0")
    page._threshold_edited(THRESHOLD_ENABLED, False)
    page.set_field("hot_pixels", "Off")  # no hot- or dead-pixel mask, as All-frame hot blank was
    page.set_field("dead_pixels", "Off")
    page.set_field("scan", "1")


@pytest.mark.parametrize("partner", [False, True], ids=["pyfai-file-alone", "with-partner"])
def test_the_calibrations_raw_frame_reads_from_the_partner_or_the_pyfai_file(tmp_path, partner):
    from xrd_tools.analysis.rsm_geometry_asset import rsm_calibration_raw_frame
    locator = _pilatus_raw_source(tmp_path, partner=partner)
    assert rsm_calibration_raw_frame(locator, project_root=tmp_path) == (195, 487)  # the stored images', not turned
    assert rsm_calibration_raw_frame("calibration/absent.json", project_root=tmp_path) is None


def test_raw_rows_columns_follow_the_calibration_when_preview_starts(qapp, tmp_path):
    """Maintainer, 2026-11-27: "the detector was initially set to eiger2 500k. i changed it to pilatus 100k but it
    still didn't change the number of rows and columns" and "i thought the rows and columns were supposed to update
    automatically based on the detector and images". An earlier Eiger left 512 x 1028 in Rows/Columns, so his
    Pilatus 100K RAW frames were refused ("raw detector layout does not match the exact file size"). His sequence:
    the calibration is named while Rows/Columns still hold the Eiger's, the pyFAI file first, its partner saved later
    under the same name."""
    locator = _pilatus_raw_source(tmp_path, partner=False)
    primary = tmp_path / locator
    native = primary.read_bytes()
    primary.unlink()
    page = _page(qapp)
    try:
        _on_raw_source(page, qapp, tmp_path, locator)
        page.set_field("adv_rows", "512"); page.set_field("adv_columns", "1028")  # the Eiger 2 500K's, left over
        primary.write_bytes(native)
        refusal = _preview(page, qapp)
        assert "exact file size" not in refusal and "xrayutilities partner" in refusal, refusal
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("195", "487")
        page.set_field("adv_rows", "194")
        assert "xrayutilities partner" in _preview(page, qapp)
        assert page._value("adv_rows") == "194"
        _pilatus_raw_source(tmp_path, partner=True)  # the window saves the partner beside the same pyFAI file
        page.set_field("adv_rows", "512"); page.set_field("adv_columns", "1028")
        assert "Preview ready" in _preview(page, qapp)
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("195", "487")
    finally:
        _close(page, qapp)


def test_native_only_save_adopts_the_recorded_mask_and_raw_decoder_for_make_mask(qapp, tmp_path):
    from threading import Event

    import fabio

    from xrd_tools.integrate.calibration_setup import RawLayout, save_descriptive_calibration

    locator = _pilatus_raw_source(tmp_path, partner=True)
    primary = tmp_path / locator
    standalone = primary.with_name("native.json")
    mask = tmp_path / "run-mask.npy"
    excluded = np.zeros((195, 487), dtype=bool)
    excluded[6, 7] = True
    np.save(mask, excluded)
    saved = save_descriptive_calibration(
        primary, standalone, project_root=tmp_path, native_only=True, raw_layout=RawLayout(">i4", 8), mask_path=mask,
    )
    assert saved.xu_path is None
    image = tmp_path / "source" / "images" / "RSM_synth_scan1_0000.raw"
    pixels = np.zeros((195, 487), dtype=">i4")
    pixels[24, 91] = 258
    image.write_bytes(b"RAW-0001" + pixels.tobytes())
    page = _page(qapp)
    try:
        _on_raw_source(page, qapp, tmp_path, locator)
        page._calibration_project = str(tmp_path)
        page._adopt_calibration(standalone)
        page._make_mask()
        assert page._authoring_dialogs, page.run_bar.readinessLabel.full_text()
        dialog = page._authoring_dialogs[-1]
        dialog.set_source_path(image)
        cancelled = Event()
        cancelled.set()  # Read and stage the frame with the real decoder, then skip the interactive editor.
        staging = tmp_path / "mask-staging"
        dialog._run((dialog._source, 0, str(staging), 0), cancelled, lambda *_: None)
        staged, = staging.glob("frame-*/*.edf")
        actual = fabio.open(staged).data
        assert actual.shape == (195, 487) and actual[24, 91] == 258
        assert int(page._value("adv_header")) == 8 and np.dtype(page._value("adv_dtype")).str == ">i4"
        assert (tmp_path / page._value("mask_path")).resolve() == mask
        refusal = "no xrayutilities partner"
        assert refusal in _preview(page, qapp)
        page.begin_run()
        assert refusal in page.run_bar.readinessLabel.full_text()
        page.run_bar.liveButton.click()
        assert page.run_bar.is_live()
        page.begin_run()
        assert refusal in page.run_bar.readinessLabel.full_text() and not page._live_watcher.busy
        with pytest.raises(ValueError, match=refusal):
            page._capture_run_workflow()
    finally:
        _close(page, qapp)


def test_native_calibration_fallback_does_not_read_through_a_project_directory_link(qapp, tmp_path, monkeypatch):
    from xrd_tools.integrate import calibration_setup

    project, outside = tmp_path / "project", tmp_path / "outside"
    project.mkdir()
    locator = _pilatus_raw_source(outside, partner=False)
    try:
        (project / "calibration").symlink_to(outside / "calibration", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("directory links are unavailable")
    external_reads = []
    read = calibration_setup._read

    def record_read(path, *args, **kwargs):
        if path.is_relative_to(outside):
            external_reads.append(path.name)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(calibration_setup, "_read", record_read)
    page = _page(qapp)
    try:
        page.set_field("project_root", str(project))
        page.set_field("geometry_path", locator)
        refusal = _preview(page, qapp)
        assert "exact file inside the Project" in refusal
        assert not external_reads, external_reads
    finally:
        _close(page, qapp)


def test_raw_rows_columns_follow_a_calibration_chosen_and_one_saved_from_the_window(qapp, tmp_path):
    """Choosing a calibration sets Rows/Columns at once, and so does the window saving one under the name the row
    already holds (its row does not change)."""
    from tests.core.test_turned_detector import _write_pair_pins

    locator = _pilatus_raw_source(tmp_path, partner=True)
    page = _page(qapp)
    try:
        page.set_field("project_root", str(tmp_path))
        page.set_field("adv_rows", "512"); page.set_field("adv_columns", "1028")
        page.set_field("geometry_path", locator)
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("195", "487")
        page.set_field("adv_rows", "512"); page.set_field("adv_columns", "1028")
        page._calibration_project = str(tmp_path)
        page._adopt_calibration(locator)
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("512", "1028")
        primary = tmp_path / locator
        primary.write_bytes(primary.read_bytes() + b"\n")
        _write_pair_pins(primary, primary.with_suffix(".xu.json"))
        page._adopt_calibration(locator)
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("195", "487")
    finally:
        _close(page, qapp)


def test_rsm_restores_the_raw_decoder_from_the_calibration_after_stale_settings(qapp, tmp_path):
    locator = _pilatus_raw_source(tmp_path, partner=True)
    page = _page(qapp)
    try:
        _on_raw_source(page, qapp, tmp_path, locator)
        settings = page.settings()
        settings["fields"].update(adv_rows="512", adv_columns="1028")
        page.apply_settings(settings)
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("512", "1028")
        settings.pop("calibration_setup")
        page.apply_settings(settings)
        assert (page._value("adv_rows"), page._value("adv_columns")) == ("195", "487")
    finally:
        _close(page, qapp)


def test_legacy_saved_pyfai_rotation_matches_its_later_partner(tmp_path):
    import json
    from tests.core.test_turned_detector import _rough, _write_pair_pins
    from xrd_tools.analysis.rsm_geometry_asset import rsm_calibration_raw_frame
    from xrd_tools.integrate.stitch_calibration import CalibrationFit, save_calibration_pair

    path = tmp_path / "old.json"
    fit = CalibrationFit("multigeometry", {
        "calibration": _rough("Pilatus100k"),
        "provenance": {"source_motors": {"del_angle": "del", "nu_angle": "nu"},
                       "image_rotation": 270},
    }, 0., 1., 40, "synthetic fit")
    saved = save_calibration_pair(fit, path, validation_angles=[(0., 0.), (12., 0.), (25., 4.)])
    assert saved.xu_path is not None, saved.xu_refusal
    partner = Path(saved.xu_path)
    legacy = json.loads(path.read_bytes())
    del legacy["xdart_setup"]
    path.write_text(json.dumps(legacy), encoding="utf-8")
    _write_pair_pins(path, partner)
    expected = rsm_calibration_raw_frame(path, project_root=tmp_path)
    assert expected == (487, 195)
    partner.rename(tmp_path / "pending.json")
    assert rsm_calibration_raw_frame(path, project_root=tmp_path) == expected
