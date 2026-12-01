"""Checkpoint 2 RSM setup application, latest-request custody and container precedence."""

from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copytree
from threading import Event, get_ident

import numpy as np
import pytest

from tests.core.test_container_descriptor import _vendor_eiger_master
from tests.core.test_rsm_calibration_setup_stage_b_geometry import real_setup_pair
from tests.core.test_rsm_nexus_members import _write_rsm_nexus
from tests.xdart.pages.test_rsm_calibration_setup_stage_b import (
    _DRAFT, _LAYOUT, _RELATIVE, _SHAPE, _fixture, _idle, _layout, _load,
)
from tests.xdart.pages.test_rsm_calibration_setup_stage_b_run import _intent, _project_source
from tests.xdart.pages.test_rsm_eiger_source import _preview
from tests.xdart.pages.test_rsm_page import _close, _page, _wait, qapp  # noqa: F401
from xdart.gui.pages.values import ActionCompleted, ActionRefused, PageCleanup
from xdart.gui.tools.rsm_owner import RSMToolOwner
from xdart.gui.tools.rsm_values import RSMNexusMemberForm, prepare_rsm_tool_v2
from xrd_tools.integrate import calibration_setup
from xrd_tools.integrate.calibration_setup import RawLayout, read_calibration_setup, save_descriptive_calibration
from xrd_tools.io.analysis_artifact import read_analysis_artifact
from xrd_tools.io.image import read_detector_image_layout


def _saved_identity(page):
    return page.settings()["calibration_setup"]["identity"]


@pytest.mark.parametrize("changed", (False, True), ids=("same-binding", "edited-while-pending"))
def test_r2b_rsm_settles_pending_setup_without_replacing_later_edits(qapp, tmp_path, changed):
    original = real_setup_pair(tmp_path)
    spec, original_relative, _ = _project_source(tmp_path, original)
    (tmp_path / "finite").mkdir()
    target = original
    if changed:
        target = original.with_name("other.json")
        save_descriptive_calibration(original, target, project_root=tmp_path, raw_layout=RawLayout("<u2", 19))
    target_relative = target.relative_to(tmp_path).as_posix()
    target_identity = list(read_calibration_setup(target, tmp_path, purpose="xu").identity)
    preparing, release = Event(), Event()

    def held_prepare(form, **kwargs):
        preparing.set()
        assert release.wait(15), "test did not release the real Preview owner"
        return prepare_rsm_tool_v2(form, **kwargs)

    page = _page(qapp, owner=RSMToolOwner.v2(preflight_runner=held_prepare))
    try:
        _intent(page, tmp_path, original_relative, spec)
        page.begin_preview()
        _wait(page, qapp, preparing.is_set)
        page.set_field("geometry_path", target_relative)
        assert "Checking calibration setup" in page._readiness[0]
        if changed:
            page.set_field("adv_header", "21")
            page.set_field("mask_path", "")
            page.set_field("geometry_path", target_relative)
        release.set()
        _idle(page, qapp)
        effective = (page._value("adv_header"), page._value("mask_path"))
        print(f"R2b repeated async selection changed={changed!r}, ready={page._readiness[1]!r}, "
              f"Run enabled={page.run_bar.startButton.isEnabled()!r}, header and mask={effective!r}")
        assert _saved_identity(page) == target_identity
        assert page._readiness[1] and page.run_bar.startButton.isEnabled()
        assert effective == (("21", "") if changed else ("8", "mask.npy"))
        assert np.dtype(page._value("adv_dtype")).str == ("<u2" if changed else ">i4")
    finally:
        release.set()
        _close(page, qapp)


def test_r2b_rsm_late_setup_result_cannot_replace_the_winning_binding(qapp, tmp_path, monkeypatch):
    original = real_setup_pair(tmp_path)
    spec, original_relative, _ = _project_source(tmp_path, original)
    (tmp_path / "finite").mkdir()
    revised_mask = tmp_path / "revised-mask.npy"
    mask = np.zeros(_SHAPE, dtype=bool)
    mask[17, 289] = True
    np.save(revised_mask, mask)
    newer = original.with_name("descriptive-copy.json")
    saved = save_descriptive_calibration(original, newer, project_root=tmp_path,
                                         raw_layout=RawLayout("<u2", 19), mask_path=revised_mask)
    assert Path(saved.pyfai_path) == newer and saved.xu_path
    original_setup = read_calibration_setup(original, tmp_path, purpose="xu")
    newer_setup = read_calibration_setup(newer, tmp_path, purpose="xu")
    assert newer_setup.mask.sha256 == "27946d6d602494b3bb2fb48374d70e16f4442f8ea57f688890de51eb4220fc5d"

    prepare_started, release_prepare = Event(), Event()
    old_read, release_old = Event(), Event()
    new_read, release_new = Event(), Event()
    operator_thread = get_ident()

    def held_prepare(form, **kwargs):
        prepare_started.set()
        assert release_prepare.wait(15), "test did not release the real Preview owner"
        return prepare_rsm_tool_v2(form, **kwargs)

    def held_read(path, project_root, **kwargs):
        setup = read_calibration_setup(path, project_root, **kwargs)
        if prepare_started.is_set() and get_ident() != operator_thread:
            if setup.path == original and not old_read.is_set():
                old_read.set()
                assert release_old.wait(15), "test did not release the old calibration lookup"
            elif setup.path == newer and not new_read.is_set():
                new_read.set()
                assert release_new.wait(15), "test did not release the new calibration lookup"
        return setup

    monkeypatch.setattr(calibration_setup, "read_calibration_setup", held_read)
    page = _page(qapp, owner=RSMToolOwner.v2(preflight_runner=held_prepare))
    restored = _page(qapp)
    try:
        start_relative = original.with_suffix(".xu.json").relative_to(tmp_path).as_posix()
        newer_relative = newer.relative_to(tmp_path).as_posix()
        _intent(page, tmp_path, start_relative, spec)
        _idle(page, qapp)
        page.begin_preview()
        _wait(page, qapp, prepare_started.is_set)
        page.set_field("geometry_path", original_relative)
        _wait(page, qapp, old_read.is_set)
        page.set_field("geometry_path", newer_relative)
        release_old.set()
        _wait(page, qapp, new_read.is_set)
        assert _saved_identity(page) != list(original_setup.identity)
        assert page._value("geometry_path") == newer_relative

        release_new.set()
        release_prepare.set()
        _wait(page, qapp, lambda: not page.active() and page._setup_observer.running is None)
        assert _saved_identity(page) == list(newer_setup.identity)
        assert page._value("adv_header") == "19"
        assert (tmp_path / Path(page._value("mask_path"))).resolve() == revised_mask
        print("R2b released stale read, accepted newer pair, header 19 and revised mask", newer_setup.mask.sha256)

        assert page.close_and_remember().status is PageCleanup.CLEAN
        restored.restore_last_settings()
        _idle(restored, qapp)
        assert (_saved_identity(restored), restored._value("geometry_path"), restored._value("adv_header")) == (
            list(newer_setup.identity), newer_relative, "19",
        )
        assert (tmp_path / Path(restored._value("mask_path"))).resolve() == revised_mask
        print("R2b newer binding and defaults survived close and settings restore")

        companion = original.with_suffix(".xu.json.provenance.json")
        document = json.loads(companion.read_bytes())
        document["fixture_note"] = "one"
        before_bytes = json.dumps(document).encode()
        companion.write_bytes(before_bytes)
        restored.set_field("geometry_path", original_relative)
        assert "Preview ready" in _preview(restored, qapp)
        first = restored._owner.prepared.request.preflight.geometry_asset_receipt.receipt_fingerprint
        old_identity = _saved_identity(restored)
        stamp = companion.stat()
        document["fixture_note"] = "two"
        after_bytes = json.dumps(document).encode()
        companion.write_bytes(after_bytes)
        os.utime(companion, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert companion.stat().st_mtime_ns == stamp.st_mtime_ns
        assert len(after_bytes) == len(before_bytes) and before_bytes != after_bytes

        assert "Preview ready" in _preview(restored, qapp)
        renewed = restored._owner.prepared.request.preflight.geometry_asset_receipt.receipt_fingerprint
        expected = read_calibration_setup(original, tmp_path, purpose="xu")
        assert _saved_identity(restored) == list(expected.identity) != old_identity
        assert dict(expected.content_identity)["partner_provenance"] == sha256(after_bytes).hexdigest()
        assert renewed != first
        restored.begin_run()
        _wait(restored, qapp, lambda: not restored.active())
        artifact = read_analysis_artifact(tmp_path / "finite" / "beamline_scan-1_rsm.nexus")
        provenance = json.loads(artifact.provenance_json)
        assert provenance["asset"]["receipt_fingerprint"] == renewed
        print("R2b same-stat companion change invalidated earlier Preview; Run kept refreshed receipt", renewed)
    finally:
        release_old.set()
        release_new.set()
        release_prepare.set()
        for candidate in (page, restored):
            _close(candidate, qapp)


def test_r2b_rsm_portable_settings_preserve_only_same_binding_edits(qapp, tmp_path):
    first, second = (tmp_path / name for name in ("original", "relocated"))
    first.mkdir()
    second.mkdir()
    primary = _fixture(first)
    copytree(primary.parent, second / "calibration")
    original = read_calibration_setup(primary, first, purpose="xu")
    relocated = read_calibration_setup(second / _RELATIVE, second, purpose="xu")

    initial, same, moved = (_page(qapp) for _ in range(3))
    try:
        initial.set_field("project_root", str(first))
        initial.set_field("geometry_path", _RELATIVE)
        _idle(initial, qapp)
        assert _layout(initial) == (*_SHAPE, *_LAYOUT)
        for key, value in (("adv_rows", "194"), ("adv_dtype", _DRAFT[0]), ("adv_header", str(_DRAFT[1]))):
            initial.set_field(key, value)
        settings_path = tmp_path / "rsm-settings.json"
        initial._settings_path_chooser = lambda *_args: str(settings_path)
        assert initial.save() == ActionCompleted("rsm-settings-saved")
        saved = json.loads(settings_path.read_text(encoding="utf-8"))
        assert saved["calibration_setup"]["identity"] == list(original.identity)

        same._settings_path_chooser = lambda *_args: str(settings_path)
        assert same.load() == ActionCompleted("rsm-settings-loaded")
        _idle(same, qapp)
        retained = (_layout(same), _saved_identity(same), same._value("geometry_path"))
        print(f"R2b same Project {retained!r}")

        saved["fields"]["project_root"] = str(second)
        settings_path.write_text(json.dumps(saved), encoding="utf-8")
        moved._settings_path_chooser = lambda *_args: str(settings_path)
        assert moved.load() == ActionCompleted("rsm-settings-loaded")
        _idle(moved, qapp)
        reapplied = (_layout(moved), _saved_identity(moved), moved._value("geometry_path"))
        print(f"R2b relocated Project {reapplied!r}")

        before_failure = moved.settings()
        refused = _load(moved, tmp_path / "invalid.json", {
            "project_root": str(first), "geometry_path": "", "source_kind": "Bad format",
        })
        assert type(refused) is ActionRefused and "Bad format" in refused.reason
        assert moved.settings() == before_failure
        assert original.content_identity == relocated.content_identity
        assert retained == ((194, 487, *_DRAFT), list(original.identity), _RELATIVE)
        assert reapplied == ((*_SHAPE, *_LAYOUT), list(relocated.identity), _RELATIVE)
        assert original.identity != relocated.identity
    finally:
        for page in (initial, same, moved):
            _close(page, qapp)


def test_r9_container_member_shape_wins_over_an_applied_raw_record(qapp, tmp_path):
    primary = real_setup_pair(tmp_path)
    spec, locator, _ = _project_source(tmp_path, primary)
    (tmp_path / "finite").mkdir()
    for name, shape in (("matching", _SHAPE), ("mismatched", (4, 5))):
        folder = tmp_path / name
        folder.mkdir()
        _vendor_eiger_master(folder / "beamline_scan_scan001_master.h5",
                             [folder / "beamline_scan_scan001_data_000001.h5"],
                             per_seg=(2, *shape), chunks=(1, *shape), dtype=np.uint16)
    nexus = _write_rsm_nexus(tmp_path / "member.nxs", ub=True)
    page = _page(qapp)
    try:
        _intent(page, tmp_path, locator, spec)
        _idle(page, qapp)
        assert tuple(int(page._value(key)) for key in ("adv_rows", "adv_columns", "adv_header")) == (*_SHAPE, 8)
        assert np.dtype(page._value("adv_dtype")).str == ">i4"
        bound = _saved_identity(page)

        page.set_field("data_format", "spec_container")
        page.set_field("image_dir", "matching")
        page.set_field("adv_rows", "4")
        page.set_field("adv_columns", "5")
        assert "Preview ready" in _preview(page, qapp)
        _, member_shape, dtype = _container_layout(page, tmp_path / "matching" / "beamline_scan_scan001_master.h5")
        assert (member_shape, dtype) == (_SHAPE, np.dtype(np.uint16))
        print(f"R9 SPEC–Eiger prefix 8, RAW draft (4, 5), admitted container {member_shape!r} {dtype}")

        page.set_field("image_dir", "mismatched")
        refusal = _preview(page, qapp)
        assert "RSM_MEMBER_IDENTITY_MISMATCH" in refusal and "4×5" in refusal and "195×487" in refusal, refusal
        assert page._prepared_fingerprint is None
        print(f"R9 SPEC–Eiger mismatch {refusal!r}")

        page.set_field("source_kind", "NeXus")
        page.set_sources([str(nexus)])
        # This fixture records the conventional names, which the operator can keep as a local edit.
        page.set_field("adv_angle_mapping", "mu=mu, eta=eta, chi=chi, phi=phi, nu=nu, del=del")
        page.set_field("adv_rows", "4")
        page.set_field("adv_columns", "5")
        assert "Preview ready" in _preview(page, qapp)
        form_member, member_shape, dtype = _container_layout(page, nexus)
        assert type(form_member) is RSMNexusMemberForm
        assert (member_shape, dtype) == (_SHAPE, np.dtype(np.uint32))
        assert page._value("adv_header") == "8"
        assert _saved_identity(page) == bound
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        assert page.run_bar.readinessLabel.full_text() == "Saved member_rsm.nexus"
        print(f"R9 raw NeXus prefix 8, RAW draft (4, 5), admitted container {member_shape!r} {dtype}")
    finally:
        _close(page, qapp)


def _container_layout(page, path: Path):
    form_member, = page.build_form().members
    member, = page._owner.prepared.request.preflight.members
    # The product detector reader also receives the deliberately inapplicable RAW decoder fields.
    detector = read_detector_image_layout(path, detector_shape=(4, 5), raw_dtype=">i4", raw_header_skip=8)
    assert detector.shape == member.detector_shape == form_member.detector_shape
    return form_member, member.detector_shape, np.dtype(detector.dtype)
