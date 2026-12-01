"""Stage A setup custody through the mounted Stitch page, Live watcher and replay."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest
from pyqtgraph.Qt import QtCore, QtTest

from tests.core.test_stitch_operation import _native_form
from tests.core.test_turned_detector import _pair
from tests.xdart.pages.live_per_scan_support import start_live, wait_until
from tests.xdart.pages.live_preview_support import disable_preview
from tests.xdart.pages.test_live_per_scan_native import _click_run, _stop_live, _ticks
from tests.xdart.pages.test_stitch_page import _dispose, _Status, _wait, qapp  # noqa: F401
from xdart.gui.pages.services import empty_host_services
from xdart.gui.tabs.stitch.page import StitchPage
from xrd_tools.core.geometry import ImageOrientation
from xrd_tools.io.analysis_artifact import read_analysis_artifact
from xrd_tools.notebooks.workflow import WorkflowRecipe, run_workflow


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _paired_source(root, *, backend="multigeometry"):
    form = _native_form(root, "multigeometry", scans="1")
    primary = root / "cal.json"
    partner = root / "cal.xu.json"
    _pair(root, "Pilatus100k", ImageOrientation(rotation=90))
    _pin_pair(primary, partner)
    spec = Path(form.spec_path)
    spec.write_text(spec.read_text().replace("-10", "0"), encoding="utf-8", newline="\n")
    return replace(form, geometry_path=primary, backend=backend, image_rotation=90,
                   source_motors=(("del", "del"), ("nu", "nu")) if backend == "xu_hist" else form.source_motors)


def _pin_pair(primary, partner):
    sidecar = partner.with_suffix(".json.provenance.json")
    sidecar.write_text(json.dumps({"pyfai_calibration": {"sha256": _digest(primary), "file": primary.name},
                                   "xu_calibration": {"sha256": _digest(partner), "file": partner.name}}),
                       encoding="utf-8")


def _mask(root, *, changed=False):
    path = root / "edited-mask.npy"
    pixels = np.zeros((195, 487), bool)
    pixels[83:103, 197:244] = True
    if changed:
        pixels[:90] = True
    np.save(path, pixels)
    return path


def _replace_asset(asset, primary, partner):
    if asset == "mask":
        _mask(primary.parent, changed=True)
    elif asset == "partner":
        from xrd_tools.analysis.xu_stitch_calibration import _canonical_bytes
        from xrd_tools.integrate.xu_transfer import transfer_arm_to_xu
        # A second validated transfer of the same primary, with a different covered domain.
        transfer, _ = transfer_arm_to_xu(json.loads(primary.read_bytes()), image_rotation=90,
                                          validation_angles=[(0., 0.), (12., 0.), (24., 4.)])
        partner.write_bytes(_canonical_bytes(transfer))
        _pin_pair(primary, partner)
    else:
        primary.write_bytes(primary.read_bytes() + b"\n")
        _pin_pair(primary, partner)


def _admitted(provenance, kind):
    if kind == "mask":
        return provenance["plan"]["mask"]["sha256"]
    if kind == "partner":
        return provenance["asset"]["raw_sha256"]
    return provenance["geometry"]["sha256"]


def _artifact_digest(path, kind):
    payload = read_analysis_artifact(path)
    return _admitted(json.loads(payload.provenance_json), kind)


def _form_values(page):
    form = page.build_form()
    return (form.detector_shape, form.raw_dtype, form.raw_header_skip, form.image_rotation,
            str(form.mask_path), tuple(form.source_motors))


@pytest.mark.parametrize("asset", ["primary", "partner", "mask"])
def test_r8_live_binds_assets_before_the_next_scan(qapp, tmp_path, asset):
    form = _paired_source(tmp_path, backend="xu_hist" if asset == "partner" else "multigeometry")
    primary, partner = Path(form.geometry_path), tmp_path / "cal.xu.json"
    mask = _mask(tmp_path)
    selected = {"primary": primary, "partner": partner, "mask": mask}[asset]
    original_binding = _digest(selected)
    page = StitchPage(empty_host_services(_Status()))
    page.show()
    try:
        page.load_form(replace(form, mask_path=str(mask)))
        page.begin_preview()
        _wait(page, qapp)
        preview = _admitted(page._owner.prepared.requests[0].provenance, asset)
        print(f"R8 {asset} Preview selected original bytes={preview == _digest(selected)}")
        spec = Path(form.spec_path)
        first_text, rest = spec.read_text().split("#S 2 ", 1)
        spec.write_text(first_text, encoding="utf-8", newline="\n")
        page.set_field("scan", "1,2")
        disable_preview(page)
        page.run_bar.liveButton.click()
        wait_until(qapp, page.run_bar.startButton.isEnabled)
        watcher = start_live(page)
        _ticks(page, qapp)
        output = Path(form.output_path).parent
        first, second = (output / f"sample_scan{scan}_stitch1d.nexus" for scan in (1, 2))
        wait_until(qapp, lambda: first.is_file() and not page._owner.busy)
        first_digest = _artifact_digest(first, asset)
        original_output = _digest(first)
        start_values = _form_values(page)
        print(f"R8 {asset} first Live result matches Preview={first_digest == preview}")
        _replace_asset(asset, primary, partner)
        updated = _digest(selected)
        with spec.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write("#S 2 " + rest)
        _ticks(page, qapp, 3)
        wait_until(qapp, lambda: (second.is_file() or bool(watcher._refusals)) and not page._owner.busy)
        bound = _artifact_digest(second, asset) if second.is_file() else None
        reason = " ".join(row.reason for row in watcher._refusals.values()).casefold()
        asset_names = {
            "primary": ("calibration", "geometry"),
            "partner": ("partner", "xrayutilities", "xu asset"),
            "mask": ("mask",),
        }
        identifies_asset = selected.name.casefold() in reason or any(
            name in reason for name in asset_names[asset]
        )
        named_hold = bound is None and identifies_asset and any(
            word in reason for word in ("chang", "mismatch", "replaced", "identity")
        )
        mixed = bound == updated
        stable = _form_values(page) == start_values and _digest(first) == original_output
        print(f"R8 {asset} second published={bound is not None}; new bytes={mixed}; named hold={named_hold}; "
              f"form and first output unchanged={stable}")
        _stop_live(qapp, page)
        clean_stop = not watcher.busy
        page.set_field("scan", "2")
        page.set_field("output_path", str(tmp_path / "restart"))
        page.run_bar.liveButton.click()
        wait_until(qapp, page.run_bar.startButton.isEnabled)
        start_live(page)
        _ticks(page, qapp, 3)
        restarted = tmp_path / "restart" / second.name
        wait_until(qapp, lambda: restarted.is_file() and not page._owner.busy)
        restart_digest = _artifact_digest(restarted, asset)
        _stop_live(qapp, page)
        print(f"R8 {asset} clean stop={clean_stop}; restart uses new bytes={restart_digest == updated}; "
              f"second stop clean={not watcher.busy}")
    finally:
        _dispose(page, qapp)
    assert first_digest == preview == original_binding and updated != preview
    assert stable and clean_stop and not watcher.busy and restart_digest == updated
    assert bound == preview or named_hold, f"Live admitted new {asset} bytes under the old setup"


def test_r2a_native_edits_backend_roundtrip_and_export(qapp, tmp_path):
    form = _paired_source(tmp_path)
    for raw in Path(form.image_dir).glob("*.raw"):
        pixels = np.fromfile(raw, dtype="<i4")
        raw.write_bytes(b"calibration-test" + pixels.astype(">i4").tobytes())
    mask = _mask(tmp_path)
    page = StitchPage(empty_host_services(_Status()))
    page.show()
    try:
        page.load_form(form)
        page.set_field("raw_dtype", ">i4")
        page.set_field("raw_header_skip", "16")
        page.set_field("mask_path", str(mask))
        page.set_field("detector_rows", "196")
        page.begin_preview()
        _wait(page, qapp)
        mismatch_kept = str(page._value("detector_rows")) == "196"
        mismatch_refused = page._owner.prepared is None
        print(f"R2a incompatible row edit retained={mismatch_kept}; Preview refused={mismatch_refused}")
        page.set_field("detector_rows", "195")
        page.begin_preview()
        _wait(page, qapp)
        desired = _form_values(page)
        request = page._owner.prepared.requests[0]
        layout = (desired[:4] == ((195, 487), ">i4", 16, 90) and
                  _admitted(request.provenance, "mask") == _digest(mask))
        print(f"R2a valid decoder and mask admitted by Preview={layout}")
        _click_run(qapp, page)
        output = Path(form.output_path).parent / "sample_scan1_stitch1d.nexus"
        original = read_analysis_artifact(output)
        original_bytes = _digest(output)
        run_mask_matched = _artifact_digest(output, "mask") == _digest(mask)
        print(f"R2a Run committed={output.is_file()}; Run mask matches Preview={run_mask_matched}")
        saved = page.settings()
        page.set_field("raw_header_skip", "0")
        page.apply_settings(saved)
        _wait(page, qapp)
        restored = _form_values(page) == desired
        print(f"R2a settings restore exact effective values={restored}")
        page.set_field("camera", "x-, z+")
        native_edit = page._value("camera")
        editor = page._rows["source_motors"].editor
        expected_mapping = "del_angle=ttH, nu_angle=nu"
        editor.setText(expected_mapping)
        QtTest.QTest.keyClick(editor, QtCore.Qt.Key.Key_Return)
        native_mapping = page._value("source_motors")
        page.set_field("backend", "xrayutilities histogram")
        locked = not page._rows["camera"].isEnabled() and page._value("camera") == "z-, x-"
        xu_mapping = (page._rows["source_motors"].isEnabled(), page._value("source_motors"))
        page.set_field("backend", "pyFAI MultiGeometry")
        draft = page._value("camera") == native_edit
        returned_mapping = page._value("source_motors")
        print(f"R2a XU shows locked calibrated camera={locked}; return restores edited native camera={draft}")
        print(f"R2a motor draft before={native_mapping!r}; XU lock and mapping={xu_mapping!r}; "
              f"return={returned_mapping!r}")
        page.set_field("camera", "z-, x-")
        editor.setText("del_angle=del, nu_angle=nu")
        QtTest.QTest.keyClick(editor, QtCore.Qt.Key.Key_Return)
        recipe = page._capture_run_workflow()
        result, = run_workflow(recipe, data_root=tmp_path,
                                       output_root=tmp_path / "replay")
        parity = (result.terminal.disposition.value == "committed" and
                  np.array_equal(original.intensity, result.payload.intensity, equal_nan=True) and
                  _admitted(result.request.provenance, "mask") == _digest(mask))
        print(f"R2a unchanged workflow exact intensity and active mask={parity}")
        _mask(tmp_path, changed=True)
        try:
            wrong, = run_workflow(recipe, data_root=tmp_path,
                                           output_root=tmp_path / "changed-replay")
            reason = str(wrong.terminal)
        except (ValueError, RuntimeError, OSError) as error:
            reason = str(error)
        changed_output = list((tmp_path / "changed-replay").rglob("*.nexus"))
        refused = not changed_output and any(word in reason.casefold() for word in ("mask", "asset", "binding"))
        print(f"R2a replay after mask replacement published={bool(changed_output)}; named refusal={refused}; "
              f"original bytes unchanged={_digest(output) == original_bytes}")
    finally:
        _dispose(page, qapp)
    assert (mismatch_kept, mismatch_refused, layout, run_mask_matched, restored, locked, draft,
            native_mapping, xu_mapping, returned_mapping, parity, refused, _digest(output) == original_bytes) == (
        True, True, True, True, True, True, True,
        expected_mapping, (False, "del=del, nu=nu"), expected_mapping, True, True, True)


# Serialized once by the released 1.2.21 exporter, with Project-relative inputs.
_LEGACY_FIELDS = '''{
  "backend": "multigeometry",
  "chi_range": null,
  "chi_range_1d": null,
  "conditioning": {"$type":"StitchConditioning","fields":{"mode":"auto","threshold_min":null,"threshold_max":null,"saturation":null}},
  "correct_solid_angle": true,
  "dark_path": null,
  "detector_shape": {"$tuple":[195,487]},
  "error_model": null,
  "expected_geometry_sha256": null,
  "flat_min_fraction": 0.1,
  "flat_path": null,
  "foil_normalization": null,
  "frame_screen": "empty",
  "frame_selector": {"$type":"StitchFrameSelector","fields":{"start_label":0,"stop_label":null,"step":1}},
  "geometry_kind": {"$enum":"StitchGeometryKind","value":"pyfai_goniometer_json"},
  "geometry_path": {"$path":"source/geometry.json","root":"data"},
  "gi": null,
  "image_dir": {"$path":"source/images","root":"data"},
  "image_flip": false,
  "image_rotation": 0,
  "image_stem": "sample_scan1_",
  "map_radial_range": null,
  "map_unit": "q_A^-1",
  "mask_path": null,
  "max_frame_bytes": 268435456,
  "mode": "1d",
  "monitor_selector": null,
  "npt_1d": 64,
  "npt_azim_2d": 360,
  "npt_rad_2d": 1000,
  "output_families": {"$tuple":[]},
  "output_family": null,
  "output_path": {"$path":"output/sample_stitch1d.nexus","root":"output"},
  "overwrite": {"$enum":"AnalysisArtifactOverwrite","value":"replace"},
  "polarization_factor": 0.99,
  "poni_references": {"$tuple":[]},
  "project_root": {"$path":".","root":"data"},
  "q_range": null,
  "raw_dtype": "<i4",
  "raw_header_skip": 0,
  "sample_position": "calibrated",
  "scan": "1",
  "source_motors": {"$tuple":[{"$tuple":["del_angle","del"]},{"$tuple":["nu_angle","nu"]}]},
  "source_selection": {"$type":"StitchSourceSelection","fields":{"kind":"Spec","paths":{"$tuple":[{"$path":"source/sample","root":"data"}]},"scans":"1","stitch_all":false,"image_dir":{"$path":"source/images","root":"data"},"image_stem":"","recursive":false,"name_filter":"","nexus_entry":""}},
  "spec_path": {"$path":"source/sample","root":"data"},
  "threshold": 800000.0,
  "unit": "q_A^-1",
  "use_detector_mask": true
}'''


def test_r2a_existing_release_recipe_still_runs(tmp_path):
    from xrd_tools.analysis.stitch_operation import run_stitch_operation
    from xrd_tools.analysis.stitch_values import prepare_stitch_tool

    form = _native_form(tmp_path, "multigeometry", scans="1")
    reference = run_stitch_operation(prepare_stitch_tool(form).requests[0])
    configuration = {"schema": "operation-replay-v1",
                     "forms": [{"$type": "StitchToolForm", "fields": json.loads(_LEGACY_FIELDS)}]}
    result, = run_workflow(WorkflowRecipe("stitch", configuration), data_root=tmp_path,
                           output_root=tmp_path / "old-notebook")
    parity = np.array_equal(reference.payload.intensity, result.payload.intensity, equal_nan=True)
    print(f"R2a legacy v1 recipe result={result.terminal.disposition.value}; exact intensity={parity}")
    assert reference.terminal.disposition.value == result.terminal.disposition.value == "committed"
    assert parity


@pytest.mark.parametrize("asset", ["primary", "partner"])
def test_r2a_export_replay_binds_selected_calibration(qapp, tmp_path, asset):
    form = _paired_source(tmp_path, backend="xu_hist" if asset == "partner" else "multigeometry")
    primary, partner = Path(form.geometry_path), tmp_path / "cal.xu.json"
    selected = partner if asset == "partner" else primary
    page = StitchPage(empty_host_services(_Status()))
    try:
        page.load_form(form)
        recipe = page._capture_run_workflow()
    finally:
        _dispose(page, qapp)
    original = _digest(selected)
    successful, = run_workflow(recipe, data_root=tmp_path, output_root=tmp_path / "original")
    first = _admitted(successful.request.provenance, asset)
    _replace_asset(asset, primary, partner)
    directory = tmp_path / "changed"
    try:
        next_run, = run_workflow(recipe, data_root=tmp_path, output_root=directory)
        reason = str(next_run.terminal)
    except (ValueError, OSError, RuntimeError) as error:
        reason = str(error)
    outputs = list(directory.rglob("*.nexus"))
    new_bytes = any(_artifact_digest(path, asset) == _digest(selected) for path in outputs)
    held = not outputs and any(word in reason.casefold() for word in
                               ("calibration", "geometry", "asset", "partner", "identity", "binding"))
    print(f"R2a replay {asset} original receipt matched={first == original}; after replacement "
          f"published={bool(outputs)}; new bytes={new_bytes}; named refusal={held}")
    assert successful.terminal.disposition.value == "committed" and first == original
    assert _digest(selected) != original and held
