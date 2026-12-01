"""Replay and Live custody after restoring edits over an authored calibration."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from tests.xdart.pages.live_per_scan_support import start_live, wait_until
from tests.xdart.pages.live_preview_support import disable_preview
from tests.xdart.pages.test_calibration_setup_rows_live_replay import (
    _admitted, _artifact_digest, _digest, _paired_source,
)
from tests.xdart.pages.test_live_per_scan_native import _click_run, _stop_live, _ticks
from tests.xdart.pages.test_stitch_page import _dispose, _Status, _wait, qapp  # noqa: F401
from xdart.gui.pages.services import empty_host_services
from xdart.gui.pages.values import ActionCompleted, PageCleanup
from xdart.gui.tabs.stitch.page import StitchPage, build_stitch_page
from xrd_tools.integrate.calibration_setup import RawLayout, capture_setup_mask
from xrd_tools.integrate.stitch_calibration import CalibrationFit, paired_xu_calibration, save_calibration_pair
from xrd_tools.io.analysis_artifact import read_analysis_artifact
from xrd_tools.notebooks.workflow import run_workflow
from xrd_tools.session.instrument import InstrumentGeometry


def test_r2a_match_authored_restore_and_replay_overrides(qapp, tmp_path, monkeypatch):
    form = _paired_source(tmp_path)
    for raw in Path(form.image_dir).glob("*.raw"):
        pixels = np.fromfile(raw, dtype="<i4")
        raw.write_bytes(b"calibration-test" + pixels.astype(">i4").tobytes())
    authored_mask, override_mask = tmp_path / "authored-mask.npy", tmp_path / "override-mask.npy"
    mask = np.zeros((195, 487), bool)
    mask[83:103, 197:244] = True
    np.save(authored_mask, mask)
    mask[:90] = True
    np.save(override_mask, mask)
    frozen_override = _digest(override_mask)
    record = json.loads(Path(form.geometry_path).read_bytes())
    fit = CalibrationFit("multigeometry", {
        "calibration": record,
        "provenance": {
            "frames": [],
            "source_motors": {"del_angle": "del", "nu_angle": "nu"},
            "image_rotation": 90,
            "instrument_geometry": InstrumentGeometry().to_record(),
        },
    }, 0., 0., 0, "calibration for replay and Live custody")
    authored = tmp_path / "authored.json"
    save_calibration_pair(
        fit, authored, validation_angles=[(0., 0.), (12., 0.), (25., 4.)],
        project_root=tmp_path, mask=capture_setup_mask(authored_mask, tmp_path),
        raw_layout=RawLayout(">i4", 16),
    )
    assert paired_xu_calibration(authored).is_file()
    saved_setup = json.loads(authored.read_bytes())["xdart_setup"]
    assert saved_setup["mask"]["sha256"] == _digest(authored_mask)
    assert saved_setup["raw_layout"] == {"dtype": ">i4", "header_bytes": 16}

    def effective(page):
        form = page.build_form()
        return form.raw_dtype, form.raw_header_skip, form.image_rotation, form.mask_path

    monkeypatch.setenv("XDART_SESSION_FILE", str(tmp_path / "stitch-session.json"))
    monkeypatch.delenv("XDART_SESSION_FRESH", raising=False)
    saved_file = tmp_path / "stitch-settings.json"
    services = empty_host_services(_Status())
    handle = build_stitch_page(services, None)
    first = handle.widget
    first.load_form(form)
    first.set_field("geometry_path", str(authored))
    try:
        wait_until(qapp, lambda: first._value("mask_path") == str(authored_mask))
        first.set_field("mask_path", str(override_mask))
        expected = (">i4", 16, 90, str(override_mask))
        assert effective(first) == expected
        first._settings_path_chooser = lambda _action, _start: str(saved_file)
        assert first.save() == ActionCompleted("stitch-settings-saved")
    finally:
        wait_until(qapp, lambda: handle.close().status is PageCleanup.CLEAN)
        first.deleteLater()

    restored = StitchPage(services)
    restored.show()
    try:
        restored._settings_path_chooser = lambda _action, _start: str(saved_file)
        assert restored.load() == ActionCompleted("stitch-settings-loaded")
        wait_until(qapp, lambda: effective(restored) == expected)
        restored.begin_preview()
        _wait(restored, qapp)
        preview = restored._owner.prepared.requests[0]
        assert _admitted(preview.provenance, "mask") == frozen_override
        assert effective(restored) == expected
        _click_run(qapp, restored)
        result = Path(form.output_path).parent / "sample_scan1_stitch1d.nexus"
        assert _artifact_digest(result, "mask") == frozen_override
        original = _digest(result)
        intensity = read_analysis_artifact(result).intensity
    finally:
        _dispose(restored, qapp)

    session_page = build_stitch_page(services, None).widget
    session_page.show()
    try:
        wait_until(qapp, lambda: effective(session_page) == expected)
        replay = session_page._capture_run_workflow()
        disable_preview(session_page)
        session_page.set_field("output_path", str(tmp_path / "live"))
        session_page.run_bar.liveButton.click()
        wait_until(qapp, session_page.run_bar.startButton.isEnabled)
        start_live(session_page)
        _ticks(session_page, qapp, 3)
        live_result = tmp_path / "live" / result.name
        wait_until(qapp, lambda: live_result.is_file() and not session_page._owner.busy)
        _stop_live(qapp, session_page)
        assert _artifact_digest(live_result, "mask") == frozen_override
        np.testing.assert_array_equal(read_analysis_artifact(live_result).intensity, intensity)
    finally:
        _dispose(session_page, qapp)

    replayed, = run_workflow(replay, data_root=tmp_path, output_root=tmp_path / "replayed")
    assert replayed.terminal.disposition.value == "committed"
    assert _admitted(replayed.request.provenance, "mask") == frozen_override
    np.testing.assert_array_equal(replayed.payload.intensity, intensity)
    # Replace the active override at its bound locator. The authored default is still untouched.
    mask[:] = False
    np.save(override_mask, mask)
    with pytest.raises(ValueError, match="(?i)mask.*changed"):
        run_workflow(replay, data_root=tmp_path, output_root=tmp_path / "stale-replay")
    assert not tuple((tmp_path / "stale-replay").rglob("*.nexus"))
    assert _digest(result) == original
    assert _digest(authored_mask) == saved_setup["mask"]["sha256"]
    print("R2a authored mask A retained; restored mask B bound in Preview, Run, Live and replay; stale replay refused")
