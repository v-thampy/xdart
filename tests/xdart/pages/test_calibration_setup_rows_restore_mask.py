"""Settings identity and project-relative mask acceptance for Stitch."""

import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np

from tests.core.test_stitch_operation import _native_form
from tests.xdart.pages.test_stitch_page import _Status, _wait, qapp  # noqa: F401
from tests.xdart.pages.test_stitch_settings import _close
from xdart.gui.pages.services import empty_host_services
from xdart.gui.pages.values import ActionCompleted, ActionRefused
from xdart.gui.tabs.stitch.page import StitchPage


def _record_with_setup(source, *, rows="x+", columns="z-", mask=None):
    record = json.loads(Path(source).read_text(encoding="utf-8"))
    record["xdart_setup"] = {
        "version": 1,
        "detector": {
            "model": "Pilatus100k",
            "raw_shape": [195, 487],
            "raw_pixel_m": [0.000172, 0.000172],
            "binning": [1, 1],
            "pyfai_orientation": 3,
        },
        "camera": {"rows": rows, "columns": columns},
        "instrument": {"geometry": "psic", "motors": {"del": "del", "nu": "nu"}},
        "source_motors": {"del_angle": "del", "nu_angle": "nu"},
        "raw_layout": {"dtype": "<i4", "header_bytes": 0},
        "mask": mask,
    }
    return json.dumps(record, sort_keys=True).encode()


def _load(page, folder, basename, fields):
    document = {
        "kind": "xdart-stitch-settings", "version": 1, "fields": fields,
        "sources": page.settings()["sources"],
    }
    path = folder / basename
    path.write_text(json.dumps(document), encoding="utf-8")
    page._settings_path_chooser = lambda _action, _start: str(path)
    return page.load()


def _preview(page, app):
    page.begin_preview()
    _wait(page, app)
    ready = page._owner.prepared
    return ready.requests[0] if ready is not None and ready.requests else None


def _prepared_fields(request, geometry_hash):
    if request is None:
        return None
    geometry = request.plan.geometry
    manifest = request.manifest
    return (geometry.request.image_rotation, geometry.request.image_flip,
            geometry.sha256 == geometry_hash, len(manifest.contributions))


def test_r2b_calibration_binding_reapplies_after_legacy_restore_and_byte_replacement(qapp, tmp_path):
    form = _native_form(tmp_path, "multigeometry", scans="1")
    primary = Path(form.geometry_path)
    chosen = primary.with_name("chosen.json")
    first = _record_with_setup(primary)
    replacement = _record_with_setup(primary, rows="x-", columns="z-")
    chosen.write_bytes(first)
    before_stat = chosen.stat()
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(form)
        starting_path = Path(page._value("geometry_path")).name
        result = _load(page, tmp_path, "older.json", {
            "project_root": str(tmp_path),
            "geometry_path": str(chosen),
            "camera": "x-, z+",
        })
        _wait(page, qapp)
        adopted = (result == ActionCompleted("stitch-settings-loaded"), starting_path,
                   Path(page._value("geometry_path")).name, page._value("camera"))
        print(f"R2b older restore {adopted!r}")

        page.set_field("raw_dtype", "uint32")
        original_request = _preview(page, qapp)
        draft = page.build_form().raw_dtype
        preview = _prepared_fields(original_request, hashlib.sha256(first).hexdigest())
        print(f"R2b unchanged preview dtype={draft!r} request={preview!r}")

        chosen.write_bytes(replacement)
        os.utime(chosen, ns=(before_stat.st_atime_ns, before_stat.st_mtime_ns))
        after_stat = chosen.stat()
        replaced = (after_stat.st_size == before_stat.st_size,
                    after_stat.st_mtime_ns == before_stat.st_mtime_ns, replacement != first)
        next_request = _preview(page, qapp)
        prepared = _prepared_fields(next_request, hashlib.sha256(replacement).hexdigest())
        fresh = (page._value("camera"), page.build_form().raw_dtype, prepared,
                 original_request is not None and next_request is not None
                 and original_request.plan.geometry.sha256 != next_request.plan.geometry.sha256)
        print(f"R2b same-stat replacement {replaced!r} next={fresh!r}")
    finally:
        _close(page, qapp)

    assert replaced == (True, True, True)
    assert (adopted, draft, preview, fresh) == (
        (True, "geometry.json", "chosen.json", "x+, z-"),
        "<u4", (0, False, True, 2),
        ("x-, z-", "<i4", (180, True, True, 2), True),
    )


def test_r2b_partial_restore_merges_and_failed_restore_rolls_back(qapp, tmp_path):
    form = _native_form(tmp_path, "multigeometry", scans="1")
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(form)
        page.set_field("raw_dtype", "uint32")
        initial_form = page.build_form()
        accepted = _load(page, tmp_path, "partial.json", {"npt_1d": "71"})
        merged_form = page.build_form()
        merge = (accepted == ActionCompleted("stitch-settings-loaded"),
                 merged_form.geometry_path == initial_form.geometry_path,
                 merged_form.raw_dtype, merged_form.npt_1d)
        print(f"R2b partial merge {merge!r}")
        before = page.settings()
        refused = _load(page, tmp_path, "invalid.json", {
            "source_kind": "TIFF stack",
            "geometry_path": str(tmp_path / "otherwise-changed.json"),
        })
        rollback = (type(refused) is ActionRefused, refused.reason, page.settings() == before,
                    page.build_form().fingerprint == merged_form.fingerprint)
        print(f"R2b refused restore {rollback!r}")
    finally:
        _close(page, qapp)

    assert merge == (True, True, "<u4", 71)
    assert rollback == (True, "Source: 'TIFF stack' is not one of its choices", True, True)


def _masked_project(root):
    root.mkdir()
    form = _native_form(root, "multigeometry", scans="1")
    mask = root / "masks" / "beam.npy"
    mask.parent.mkdir()
    pixels = np.zeros(form.detector_shape, dtype=np.uint8)
    pixels[7, 19] = 1
    np.save(mask, pixels)
    digest = hashlib.sha256(mask.read_bytes()).hexdigest()
    primary = Path(form.geometry_path)
    authored = primary.with_name("selected.json")
    authored.write_bytes(_record_with_setup(primary, mask={
        "base": "project", "path": r"masks\beam.npy", "sha256": digest,
    }))
    return form, authored, mask, digest


def _mask_from_preview(request, mask):
    mask_receipt = None if request is None else request.plan._mask_receipt
    return (request is not None,
            mask_receipt is not None and Path(mask_receipt.resolved_path) == mask,
            None if mask_receipt is None else mask_receipt.sha256)


def _mask_from_run(page, app, request):
    page.begin_run()
    _wait(page, app)
    if request is None or not Path(request.module.output.target).is_file():
        return False, None, None
    with h5py.File(request.module.output.target, "r") as output:
        provenance = json.loads(output["entry/stitch/provenance_json"][()])
    mask = provenance["plan"].get("mask")
    return (True, mask["relative_path"] if mask else None, mask["sha256"] if mask else None)


def test_r7_project_mask_applies_in_preview_run_and_after_relocation(qapp, tmp_path):
    first, primary_a, mask_a, digest = _masked_project(tmp_path / "a")
    second, primary_b, mask_b, digest_b = _masked_project(tmp_path / "b")
    assert digest == digest_b and primary_a.read_bytes() == primary_b.read_bytes()
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(first)
        page.set_field("geometry_path", str(primary_a))
        preview_a = _preview(page, qapp)
        observed_a = (_mask_from_preview(preview_a, mask_a), _mask_from_run(page, qapp, preview_a))
        print(f"R7 project a preview/run {observed_a!r}")

        page.load_form(second)
        page.set_field("geometry_path", str(primary_b))
        preview_b = _preview(page, qapp)
        observed_b = (_mask_from_preview(preview_b, mask_b), _mask_from_run(page, qapp, preview_b))
        print(f"R7 project b preview/run {observed_b!r}")

        mask_b.unlink()
        missing = _preview(page, qapp)
        message = page.run_bar.readinessLabel.full_text()
        outcome = (missing is None, "mask" in message.casefold(), message)
        print(f"R7 missing project mask {outcome!r}")
    finally:
        _close(page, qapp)

    expected = ((True, True, digest), (True, "masks/beam.npy", digest))
    assert (observed_a, observed_b, outcome[:2]) == (expected, expected, (True, True))


def test_r7_explicit_mask_outside_project_still_refuses(qapp, tmp_path):
    form, primary, inner_mask, _ = _masked_project(tmp_path / "project")
    outside_mask = tmp_path / "outside.npy"
    outside_mask.write_bytes(inner_mask.read_bytes())
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(form)
        page.set_field("geometry_path", str(primary))
        page.set_field("mask_path", str(outside_mask))
        refused = _preview(page, qapp)
        message = page.run_bar.readinessLabel.full_text()
        result = (refused is None, message)
        print(f"R7 outside Project mask {result!r}")
    finally:
        _close(page, qapp)

    assert result[0]
    assert message.startswith("INPUT_OUTSIDE_PROJECT:")
    assert message.endswith("mask must resolve inside the selected Project root")


def test_r7_changes_only_project_to_rebind_the_relative_calibration_and_mask(qapp, tmp_path):
    second, primary_b, mask_b, _ = _masked_project(tmp_path / "b")
    first, primary_a, mask_a, _ = _masked_project(tmp_path / "b" / "a")
    relative = primary_a.relative_to(first.project_root).as_posix()
    assert relative == primary_b.relative_to(second.project_root).as_posix()
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(first)
        page.set_field("geometry_path", relative)
        _wait(page, qapp)
        before = (page._value("geometry_path"), page.build_form().mask_path)
        print(f"R7 relative selection before project-only change {before!r}")
        page.set_field("project_root", str(second.project_root))
        _wait(page, qapp)
        after = (page._value("geometry_path"), page.build_form().mask_path)
        print(f"R7 retained relative selection after project-only change {after!r}")
    finally:
        _close(page, qapp)

    assert (before, after) == ((relative, str(mask_a)), (relative, str(mask_b)))
