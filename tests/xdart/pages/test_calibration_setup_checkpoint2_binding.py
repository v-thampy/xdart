"""Exercise persistent and in-flight Stitch calibration bindings through page actions."""

from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import pytest

from tests.core.test_calibration_setup_rows_core import _copied_preframe_data
from tests.core.test_stitch_operation import _native_form
from tests.xdart.pages.live_per_scan_support import wait_until
from tests.xdart.pages.test_calibration_setup_rows_gui import _shipped_beamline_calibration
from tests.xdart.pages.test_calibration_setup_rows_restore_mask import _preview, _record_with_setup
from tests.xdart.pages.test_stitch_page import _Status, _wait, qapp  # noqa: F401
from tests.xdart.pages.test_stitch_settings import _close
from tests.xdart.scattering.test_lt_data_format import _choose
from xdart.gui.pages.services import empty_host_services
from xdart.gui.pages.values import ActionCompleted, ActionRefused, PageCleanup
from xdart.gui.tabs.stitch.page import StitchPage, build_stitch_page
from xrd_tools.analysis.stitch_values import bind_stitch_form_assets
from xrd_tools.io.analysis_artifact import read_analysis_artifact
from xrd_tools.io.frame_view import read_contributing_frame_view


def _new_page():
    return StitchPage(empty_host_services(_Status()))


def _close_handle(handle, qapp):
    def closed():
        return handle.close().status is PageCleanup.CLEAN

    wait_until(qapp, closed)
    handle.widget.deleteLater()
    qapp.processEvents()


def _replaced_bytes(path, raw):
    before = path.stat()
    assert len(raw) == before.st_size and raw != path.read_bytes()
    path.write_bytes(raw)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def test_r2b_restore_matching_identity_and_rollback_owned_state(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "session.json"))
    form = _native_form(tmp_path, "multigeometry", scans="1")
    primary = Path(form.geometry_path)
    chosen = primary.with_name("chosen.json")
    chosen.write_bytes(_record_with_setup(primary))
    replacement = _record_with_setup(primary, rows="x-", columns="z-")
    bad = primary.with_name("future.json")
    invalid = json.loads(chosen.read_bytes())
    invalid["xdart_setup"]["version"] = 2
    bad.write_text(json.dumps(invalid), encoding="utf-8")

    handle = build_stitch_page(empty_host_services(_Status()), None)
    page = handle.widget
    page.load_form(form)
    page.set_field("geometry_path", str(chosen))
    page.set_field("raw_dtype", "uint32")
    path = tmp_path / "stitch-settings.json"
    page._settings_path_chooser = lambda *_: str(path)
    assert page.save() == ActionCompleted("stitch-settings-saved")
    _close_handle(handle, qapp)

    restored = build_stitch_page(empty_host_services(_Status()), None)
    other = _new_page()
    try:
        assert restored.widget.build_form().raw_dtype == "<u4"
        other._settings_path_chooser = lambda *_: str(path)
        assert other.load() == ActionCompleted("stitch-settings-loaded")
        assert other.build_form().raw_dtype == "<u4"
        _replaced_bytes(chosen, replacement)
        assert other.load() == ActionCompleted("stitch-settings-loaded")
        assert (other.build_form().raw_dtype, other.build_form().image_flip) == ("<i4", True)
        prepared = _preview(other, qapp)
        assert prepared is not None, other.run_bar.readinessLabel.full_text()
        assert prepared.plan.geometry.sha256 == sha256(replacement).hexdigest()
        before = other.settings()
        prepared_revision = other._prepared_revision
        document = json.loads(path.read_bytes())
        document["fields"]["geometry_path"] = str(bad)
        refused_path = tmp_path / "refused-settings.json"
        refused_path.write_text(json.dumps(document), encoding="utf-8")
        other._settings_path_chooser = lambda *_: str(refused_path)
        failure = other.load()
        assert isinstance(failure, ActionRefused) and "version" in failure.reason.lower()
        assert other.settings() == before
        assert other._prepared_revision == prepared_revision == other._revision
        assert other._owner.prepared.requests[0] is prepared
        print("matching file/session kept <u4; replacement applied <i4 and flip; refused restore retained the plan")
    finally:
        _close(other, qapp)
        _close_handle(restored, qapp)


@pytest.mark.parametrize("companion", ["primary", "partner"])
def test_r2b_consulted_companion_and_latest_capture(qapp, tmp_path, companion):
    form = _native_form(tmp_path, "multigeometry", scans="1")
    primary = _shipped_beamline_calibration(tmp_path)
    pyfai_provenance = primary.with_suffix(".json.provenance.json")
    xu_provenance = primary.with_suffix(".xu.json.provenance.json")
    if companion == "partner":
        pyfai_provenance.unlink()
    observed = pyfai_provenance if companion == "primary" else xu_provenance
    page = _new_page()
    try:
        page.load_form(form)
        page.set_field("geometry_path", str(primary))
        assert page._instrument().motor("eta") == "eta"
        previous = page._calibration_setup.identity
        edited = observed.read_bytes().replace(b'"eta": "eta"', b'"eta": "th1"')
        _replaced_bytes(observed, edited)
        page.begin_preview()
        _wait(page, qapp)
        assert page._calibration_setup.identity != previous
        assert page._instrument().motor("eta") == "th1"

        if companion == "partner":
            partner = primary.with_suffix(".xu.json")
            partner.write_bytes(partner.read_bytes() + b"\n")
            page.begin_preview()
            _wait(page, qapp)
            assert page._calibration_setup.partner_path is None
        chosen = Path(form.geometry_path).with_name("chosen.json")
        chosen.write_bytes(_record_with_setup(form.geometry_path))
        page.load_form(form)
        page.begin_preview()
        assert page.active()  # its outputs planned, then each checked at its turn (SKIP-REFUSED-SCANS-1224)
        page.set_field("geometry_path", str(primary))
        assert page._setup_observer.computing
        page.set_field("geometry_path", str(chosen))
        wait_until(qapp, lambda: not page._setup_observer.computing and not page._owner.busy)
        assert page._calibration_setup.path == chosen
        assert page._calibration_setup.primary_sha256 == sha256(chosen.read_bytes()).hexdigest()
        assert page._prepared_revision is None

        page.begin_preview()
        assert page.active()  # its outputs planned, then each checked at its turn (SKIP-REFUSED-SCANS-1224)
        page.set_field("geometry_path", str(primary))
        assert page._setup_observer.computing
        wait_until(qapp, lambda: page.shutdown().status is PageCleanup.CLEAN)
        assert page._calibration_setup.path == chosen
        print(f"{companion} provenance reloaded; latest selection won; close rejected pending earlier calibration")
    finally:
        _close(page, qapp)


def test_r4a_confirmed_legacy_turn_preserves_pinned_science(qapp, tmp_path):
    _copied_preframe_data(tmp_path)
    old = tmp_path / "LaB6_11p27keV_dist_p33m_scan7.json"
    form = _native_form(tmp_path, "multigeometry", scans="1")
    rows, columns = np.ogrid[:512, :1028]
    pixels = (10 + rows % 53 + columns % 37).astype("<i4")
    for raw in Path(form.image_dir).glob("*.raw"):
        pixels.tofile(raw)
    first, reopened = _new_page(), _new_page()
    try:
        first.load_form(replace(form, detector_shape=(512, 1028), image_rotation=180))
        first.set_field("geometry_path", str(old))
        assert _preview(first, qapp) is None
        assert "confirm" in first.run_bar.readinessLabel.full_text().lower()
        _choose(qapp, first._rows["camera"], "x+, z-")
        request = _preview(first, qapp)
        assert request is not None and request.plan.geometry.request.image_rotation == 0
        reopened.apply_settings(first.settings())
        same = _preview(reopened, qapp)
        assert same is not None and same.plan.geometry.request.image_rotation == 0
        assert same.plan.geometry.sha256 == request.plan.geometry.sha256
        reopened.begin_run()
        _wait(reopened, qapp, catalog=True)
        output, = (tmp_path / "output").glob("*.nexus")
        payload = read_analysis_artifact(output)
        scan = payload.contributing_frames[0]["key"].split("/")[0][5:]
        frame = read_contributing_frame_view(output, 0, scan=scan, artifact_payload=payload, full_raw=True)
        assert payload.provenance_json == same.provenance_json
        np.testing.assert_array_equal(frame.raw, pixels)
        print("explicit legacy turn 0 admitted, restored and committed unchanged asymmetric RAW pixels")
    finally:
        _close(first, qapp)
        _close(reopened, qapp)


def test_load_form_checks_captured_calibration_and_mask_before_applying(qapp, tmp_path):
    form = _native_form(tmp_path, "multigeometry", scans="1")
    primary = Path(form.geometry_path)
    primary.write_bytes(_record_with_setup(primary))
    mask = tmp_path / "source-mask.npy"
    pixels = np.zeros(form.detector_shape, dtype=bool)
    pixels[7, 19] = True
    np.save(mask, pixels)
    bound = bind_stitch_form_assets(replace(form, mask_path=str(mask), image_rotation=0, image_flip=False))
    page = _new_page()
    try:
        page.load_form(bound)
        prepared = _preview(page, qapp)
        assert prepared is not None, page.run_bar.readinessLabel.full_text()
        saved = page.settings()
        assert page._form_with_calibration().expected_mask_sha256 == bound.expected_mask_sha256
        pixels[7, 19] = False
        np.save(mask, pixels)
        with pytest.raises(ValueError, match=r"Mask source-mask\.npy changed"):
            page.load_form(bound)
        assert page.settings() == saved and page._owner.prepared.requests[0] is prepared
        assert _preview(page, qapp) is None
        assert "source-mask.npy changed" in page.run_bar.readinessLabel.full_text()
        pixels[7, 19] = True
        np.save(mask, pixels)
        replacement = _record_with_setup(primary, rows="x-", columns="z-")
        _replaced_bytes(primary, replacement)
        with pytest.raises(ValueError, match="Calibration.*changed"):
            page.load_form(bound)
        assert page.settings() == saved
    finally:
        _close(page, qapp)
