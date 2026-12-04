"""Stage B's decoder, exact angle occurrences, and mask at RSM's run boundaries."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from tests.core.test_calibration_setup_rows_core import _repin
from tests.core.test_rsm_calibration_setup_stage_b_geometry import real_setup_pair
from tests.xdart.pages.live_per_scan_support import start_live, wait_until
from tests.xdart.pages.live_preview_support import disable_preview
from tests.xdart.pages.test_live_per_scan_native import _stop_live, _ticks
from tests.xdart.pages.test_rsm_page import _close, _page, _wait, qapp  # noqa: F401
from xdart.gui.tabs.scattering.controls_inventory import THRESHOLD_ENABLED
from xrd_tools.analysis.rsm_operation import RSMOperationExecutionV2, run_rsm_operation_v2
from xrd_tools.analysis.rsm_values import prepare_rsm_tool_v2
from xrd_tools.integrate.calibration_setup import RawLayout, read_calibration_setup, save_descriptive_calibration
from xrd_tools.io.analysis_artifact import read_analysis_artifact
from xrd_tools.io.image import read_image
from xrd_tools.notebooks.workflow import run_workflow, workflow_from_json, workflow_to_json
from xrd_tools.rsm.coordinate_frame import RSMCoordinateFrame


ANGLES = (
    ("mu", "sample_mu", 0), ("eta", "sample_eta", 1), ("chi", "sample_chi", 0),
    ("phi", "sample_phi", 0), ("nu", "arm_nu", 0), ("del", "arm_del", 0),
)
LOCAL_MAPPING = "mu=mu, eta=sample_eta#1, chi=chi, phi=phi, nu=nu, del=del"
SHAPE = (195, 487)


def _project_source(root, primary):
    folder = root / "images"
    folder.mkdir()
    spec = root / "beamline_scan"
    spec.write_text(
        "#F beamline_scan\n#E 1\n#D Mon Jan 15 10:30:00 2024\n#O0 energy\n"
        "#S 1 ascan eta 0.35 0.55 1 1\n#D Mon Jan 15 10:30:00 2024\n"
        "#P0 15199.993\n#G3 1 0 0 0 1 0 0 0 1\n#N 12\n"
        "#L mu  sample_eta  chi  phi  nu  del  sample_mu  sample_eta  sample_chi  sample_phi  arm_nu  arm_del\n"
        "10 14 20 30 4 5 -1.2 .35 88 3.3 1.5 .35\n"
        "11 15 22 31 5 7 .4 .55 89 2 .3 .5\n",
        encoding="utf-8", newline="\n",
    )
    for label in range(2):
        pixels = np.full(SHAPE, 16 + label, dtype=">i4")
        pixels[193, 294] = 258 + label
        (folder / f"beamline_scan_scan1_{label:04d}.raw").write_bytes(b"RAW-0001" + pixels.tobytes())
    return spec, primary.relative_to(root).as_posix(), folder / "beamline_scan_scan1_0000.raw"


def _intent(page, root, locator, spec):
    page.set_field("project_root", str(root))
    page.set_field("output_path", str(root / "finite"))
    page.set_sources([str(spec)])
    page.set_field("image_dir", "images")
    page.set_field("scan", "1")
    page.set_field("adv_dtype", "int32")
    page.set_field("adv_header", "8")
    page.set_field("adv_angle_mapping", LOCAL_MAPPING)
    page.set_field("normalization", "None")
    page.set_field("coordinates", RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU.display_name)
    page.set_field("offset", "0")
    page.set_field("hot_pixels", "Off")  # no hot- or dead-pixel mask, as All-frame hot blank was
    page.set_field("dead_pixels", "Off")
    page._threshold_edited(THRESHOLD_ENABLED, False)
    for key, value in zip(("grid_h", "grid_k", "grid_l"), ("12", "16", "20"), strict=True):
        page.set_field(key, value)
    page.set_field("geometry_path", locator)


def _queue_source(root, primary):
    spec, locator, raw = _project_source(root, primary)
    text = spec.read_text().replace("-1.2 .35 88", "-1.2 -.35 88").replace(".4 .55 89", ".4 -.55 89")
    first_scan = text[text.index("#S 1 "):]
    spec.write_text(text + "\n" + first_scan.replace("#S 1 ", "#S 2 ", 1).replace("-.35 88", "-.45 88")
                    + "\n" + first_scan.replace("#S 1 ", "#S 3 ", 1).replace("-.35 88", "-.65 88"),
                    encoding="utf-8", newline="\n")
    for image in raw.parent.glob("*scan1_*.raw"):
        for scan in (2, 3):
            image.with_name(image.name.replace("scan1_", f"scan{scan}_")).write_bytes(image.read_bytes())
    return spec, locator, raw


@pytest.mark.parametrize("when", ("before_turn", "before_run", "dark_before_run", "flat_before_run", "retry_calibration"))
def test_rsm_queue_stops_after_a_shared_calibration_asset_changes(qapp, tmp_path, monkeypatch, when):
    primary = real_setup_pair(tmp_path)
    spec, locator, raw = _queue_source(tmp_path, primary)
    mask = tmp_path / "mask.npy"
    role = next((role for role in ("dark", "flat") if when == f"{role}_before_run"), None)
    image = tmp_path / f"{role}.npy" if role else mask
    if role is not None:
        np.save(image, np.full(SHAPE, 1 if role == "flat" else 0, dtype=np.float32))
    saved = tmp_path / "finite"
    first, second, third = (saved / f"beamline_scan-{index}_rsm.nexus" for index in (1, 2, 3))
    removed = {}
    if when == "retry_calibration":
        for path in raw.parent.glob("*scan2_*.raw"):
            removed[path] = path.read_bytes()
            path.unlink()

    run = RSMOperationExecutionV2.run
    called = []

    def change_correction():
        pixels = np.load(image)
        pixels[17, 289] = 2 if role is not None else not pixels[17, 289]
        np.save(image, pixels)

    def exercise(execution, **kwargs):
        target = Path(execution.request.module.output.target)
        called.append(target)
        if target == second and when.endswith("before_run"):
            change_correction()
        result = run(execution, **kwargs)
        if target == first:
            assert result.terminal.disposition.value == "committed"
            if when == "before_turn":
                change_correction()
            elif when == "retry_calibration":
                for path, data in removed.items():
                    path.write_bytes(data)
                primary.write_bytes(primary.read_bytes() + b"\n")
                _repin(primary)
        return result

    monkeypatch.setattr(RSMOperationExecutionV2, "run", exercise)
    page = _page(qapp)
    try:
        _intent(page, tmp_path, locator, spec)
        if role is not None:
            page.set_field(f"{role}_path", str(image))
        page.set_field("scan", "1,2,3")
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        status = page.run_bar.readinessLabel.full_text()
        assert first.is_file() and not second.exists() and not third.exists(), status
        assert called == ([first, second] if when.endswith("before_run") else [first]), status
        if when == "retry_calibration":
            assert "calibration" in status.lower() and "changed" in status.lower(), status
        else:
            assert (role or "mask") in status.lower() and "changed" in status.lower(), status
        assert not status.startswith("Saved 1 of 3") and third.name not in status, status
    finally:
        _close(page, qapp)


def test_gi_corrected_rsms_save_the_same_science_in_a_queue_or_alone(qapp, tmp_path):
    from tests.xdart.pages.test_rsm_page_gi import _set_row

    spec, locator, _ = _queue_source(tmp_path, real_setup_pair(tmp_path))
    page = _page(qapp)
    try:
        _intent(page, tmp_path, locator, spec)
        _set_row(page._gi_corrections.rows["footprint"], "Unbounded")
        page.set_field("scan", "1,3")
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        assert page.run_bar.readinessLabel.full_text() == "Saved 2 of 2 RSMs"
        queued = []
        for scan in (1, 3):
            name = f"beamline_scan-{scan}_rsm.nexus"
            payload = read_analysis_artifact(tmp_path / "finite" / name)
            queued.append(payload)
            page.set_field("output_path", str(tmp_path / "alone"))
            page.set_field("scan", str(scan))
            page.begin_run()
            _wait(page, qapp, lambda: not page.active())
            alone = read_analysis_artifact(tmp_path / "alone" / name)
            np.testing.assert_array_equal(payload.intensity, alone.intensity)
            for (axis, values), (other_axis, other_values) in zip(payload.axes, alone.axes, strict=True):
                assert axis == other_axis
                np.testing.assert_array_equal(values, other_values)
            assert (json.loads(payload.provenance_json)["plan"]["frame_corrections"]["gi_corrections_digest"]
                    == json.loads(alone.provenance_json)["plan"]["frame_corrections"]["gi_corrections_digest"])
        assert queued[0].result_fingerprint != queued[1].result_fingerprint
    finally:
        _close(page, qapp)


def _projection(plan, member, raw):
    options = member["source_options"]["read_image_kwargs"]
    shape = tuple(options["detector_shape"])
    dtype = np.dtype(options["raw_dtype"]).str
    header = options["raw_header_skip"]
    decoded = read_image(raw, detector_shape=shape, raw_dtype=dtype, raw_header_skip=header)
    selectors = member["geometry_binding"]["motor_selectors"]
    angles = tuple((row["role"], row["name"], row["occurrence"]) for row in selectors)
    mask = plan.get("frame_corrections", {}).get("mask")
    return shape, dtype, header, int(decoded[193, 294]), angles, None if mask is None else mask["sha256"]


def _request_projection(request, raw):
    return _projection(request.plan.to_provenance(), request.preflight.members[0].to_provenance(), raw)


def _stored_projection(path, raw):
    artifact = read_analysis_artifact(path)
    provenance = json.loads(artifact.provenance_json)
    return artifact, _projection(provenance["plan"], provenance["members"][0], raw)


def test_r9_rsm_uses_the_calibration_defaults_at_all_capture_boundaries(qapp, tmp_path):
    from xrd_tools.analysis.rsm_operation import MetadataColumnSelector

    spec, locator, raw = _project_source(tmp_path, real_setup_pair(tmp_path))
    mask = tmp_path / "mask.npy"
    expected = SHAPE, ">i4", 8, 258, ANGLES, sha256(mask.read_bytes()).hexdigest()
    finite, live = (tmp_path / directory for directory in ("finite", "live"))
    finite.mkdir()
    live.mkdir()
    page = _page(qapp)
    page.show()
    seen = {}
    try:
        _intent(page, tmp_path, locator, spec)
        print("R9 selected decoder, mapping, mask",
              tuple(page._value(name) for name in ("adv_dtype", "adv_header", "adv_angle_mapping", "mask_path")))
        page.begin_preview()
        _wait(page, qapp, lambda: not page.active())
        prepared = page._owner.prepared
        print("R9 Preview", page.run_bar.readinessLabel.full_text())
        if prepared:
            seen["Preview"] = _request_projection(prepared.request, raw)
        print("R9 Preview admitted", seen.get("Preview"))

        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        run_path = finite / "beamline_scan-1_rsm.nexus"
        reference = None
        if run_path.is_file():
            reference, seen["Run"] = _stored_projection(run_path, raw)
        print("R9 Run", page.run_bar.readinessLabel.full_text(), seen.get("Run"))

        recipe = page._capture_run_workflow()
        encoded = workflow_from_json(workflow_to_json(recipe))
        result, = run_workflow(encoded, data_root=tmp_path, output_root=tmp_path / "replay")
        seen["Replay"] = _request_projection(result.request, raw)
        replay_equal = reference is not None and np.array_equal(reference.intensity, result.payload.intensity,
                                                               equal_nan=True)
        print("R9 Export and replay", result.terminal.disposition.value, seen["Replay"], "identical grid", replay_equal)

        page.set_field("output_path", str(live))
        disable_preview(page)
        start_live(page)
        _ticks(page, qapp)
        live_path = live / run_path.name
        wait_until(qapp, lambda: live_path.is_file() or bool(page._live_watcher._refusals))
        live_equal = False
        if live_path.is_file():
            measured, seen["Live"] = _stored_projection(live_path, raw)
            live_equal = reference is not None and np.array_equal(reference.intensity, measured.intensity,
                                                                  equal_nan=True)
        print("R9 per-scan Live", seen.get("Live"), "identical grid", live_equal)
        _stop_live(qapp, page)

        # Compare to the same project's explicit headless form, independent of how the page applies defaults.
        form = page.build_form()
        selectors = tuple((role, MetadataColumnSelector(name, occurrence)) for role, name, occurrence in ANGLES)
        member, = form.members
        control_folder = tmp_path / "explicit"
        control_folder.mkdir()
        explicit = replace(form, members=(replace(member, raw_dtype=">i4", raw_header_skip=8,
                                                   motor_selectors=selectors),),
                           corrections=replace(form.corrections, mask_path=str(mask)),
                           output_path=control_folder / run_path.name)
        control_request = prepare_rsm_tool_v2(explicit).request
        control = _request_projection(control_request, raw)
        control_result = run_rsm_operation_v2(control_request)
        control_equal = reference is not None and np.array_equal(
            reference.intensity, control_result.payload.intensity, equal_nan=True,
        )
        print("R9 explicit headless form", control)
        print("R9 explicit headless Run", control_result.terminal.disposition.value,
              "identical grid to page Run", control_equal)
    finally:
        _close(page, qapp)

    assert control == expected
    assert replay_equal and live_equal
    assert seen == dict.fromkeys(("Preview", "Run", "Replay", "Live"), expected)
    assert control_equal


def test_r9_legacy_settings_explain_an_unverified_pair_and_direct_xu_remains_available(qapp, tmp_path):
    primary = real_setup_pair(tmp_path)
    spec, locator, _ = _project_source(tmp_path, primary)
    partner = primary.with_suffix(".xu.json")
    link = primary.with_suffix(".xu.json.provenance.json")
    (tmp_path / "finite").mkdir()
    page, restored = (_page(qapp) for _ in range(2))
    try:
        _intent(page, tmp_path, locator, spec)
        saved = page.settings()
        legacy = {key: saved[key] for key in ("kind", "version", "fields", "sources")}
        legacy["version"] = 2
        link.unlink()
        restore_error = ""
        try:
            restored.apply_settings(legacy)
        except ValueError as error:
            restore_error = str(error)
        print("R9 legacy settings association", restore_error or restored.run_bar.readinessLabel.full_text())
        restored.begin_preview()
        _wait(restored, qapp, lambda: not restored.active())
        inferred = restored._owner.prepared
        message = restore_error or restored.run_bar.readinessLabel.full_text()
        print("R9 legacy settings Preview", bool(inferred), message)

        _intent(restored, tmp_path, partner.relative_to(tmp_path).as_posix(), spec)
        restored.begin_preview()
        _wait(restored, qapp, lambda: not restored.active())
        direct = restored._owner.prepared
        print("R9 direct XU Preview", bool(direct), restored.run_bar.readinessLabel.full_text())
    finally:
        _close(page, qapp)
        _close(restored, qapp)
    assert direct
    assert inferred is None
    guidance = message.casefold()
    assert partner.name.casefold() in guidance and ("verified" in guidance or "pin" in guidance)
    assert (any(word in guidance for word in ("choose", "select", "open")) or
            ("save" in guidance and "calibrat" in guidance))


def test_r3b_rsm_selects_a_production_descriptive_copy(qapp, tmp_path):
    primary = real_setup_pair(tmp_path)
    spec, original_locator, _ = _project_source(tmp_path, primary)
    replacement = tmp_path / "revised-mask.npy"
    mask = np.zeros(SHAPE, dtype=bool)
    mask[17, 289] = True
    np.save(replacement, mask)
    target = primary.with_name("descriptive-copy.json")
    original = {file: file.read_bytes() for file in primary.parent.glob("experiment-a*")}
    before = read_calibration_setup(primary, tmp_path)
    save_descriptive_calibration(primary, target, project_root=tmp_path, expected_identity=before.identity,
                                 raw_layout=RawLayout("<u2", 19), mask_path=replacement)
    after = read_calibration_setup(target, tmp_path, purpose="xu")
    fit_unchanged = (before.record["param"] == after.record["param"] and
                     before.partner_sha256 == after.partner_sha256 and
                     all(file.read_bytes() == initial for file, initial in original.items()))
    print("R3b production Save As original bytes, numerical fit, partner unchanged", fit_unchanged)
    print("R3b production Save As exact new RAW and mask", after.raw_layout, after.mask.sha256)
    page = _page(qapp)
    try:
        _intent(page, tmp_path, original_locator, spec)
        page._calibration_project = str(tmp_path)
        page._adopt_calibration(target)
        _wait(page, qapp, lambda: not page.active())
        state = tuple(page._value(name) for name in ("adv_dtype", "adv_header", "mask_path"))
        print("R1b/R3b published path adopted", page._value("geometry_path"))
        print("R1b/R3b adopted RSM defaults", state)
    finally:
        _close(page, qapp)
    assert fit_unchanged
    assert after.raw_layout == RawLayout("<u2", 19) and after.mask.sha256 == sha256(replacement.read_bytes()).hexdigest()
    assert np.dtype(state[0]).str == "<u2" and state[1] == "19" and str(state[2]).endswith("revised-mask.npy")


def test_r9_older_settings_apply_recorded_roles_and_keep_an_absent_role_local(qapp, tmp_path):
    primary = real_setup_pair(tmp_path)
    document = json.loads(primary.read_text(encoding="utf-8"))
    del document["xdart_setup"]["instrument"]["motors"]["chi"]
    primary.write_text(json.dumps(document), encoding="utf-8")
    _repin(primary)
    spec, locator, raw = _project_source(tmp_path, primary)
    (tmp_path / "finite").mkdir()
    page, restored = (_page(qapp) for _ in range(2))
    try:
        _intent(page, tmp_path, locator, spec)
        saved = page.settings()
        legacy = {key: saved[key] for key in ("kind", "version", "fields", "sources")}
        legacy["version"] = 2
        legacy["fields"]["adv_angle_mapping"] = "mu=chi, eta=sample_eta#1, chi=mu, phi=phi, nu=nu, del=del"
        restored.apply_settings(legacy)
        print("R9 older settings sparse instrument mapping", restored._value("adv_angle_mapping"))
        restored.begin_preview()
        _wait(restored, qapp, lambda: not restored.active())
        prepared = restored._owner.prepared
        result = None if prepared is None else _request_projection(prepared.request, raw)
        print("R9 older settings Preview", restored.run_bar.readinessLabel.full_text(), result)
    finally:
        _close(page, qapp)
        _close(restored, qapp)
    assert result is not None
    assert result[4] == (*ANGLES[:2], ("chi", "mu", 0), *ANGLES[3:])


@pytest.mark.parametrize("asset", ("primary", "partner", "mask"))
def test_r9_exported_recipe_refuses_changed_calibration_and_mask_bytes(qapp, tmp_path, asset):
    primary = real_setup_pair(tmp_path)
    partner = primary.with_suffix(".xu.json")
    mask = tmp_path / "mask.npy"
    target = {"primary": primary, "partner": partner, "mask": mask}[asset]
    spec, locator, _ = _project_source(tmp_path, primary)
    (tmp_path / "finite").mkdir()
    page = _page(qapp)
    try:
        _intent(page, tmp_path, locator, spec)
        page.set_field("mask_path", str(mask))
        page.begin_preview()
        _wait(page, qapp, lambda: not page.active())
        print("R9 replay", asset, "Preview", page.run_bar.readinessLabel.full_text())
        recipe = workflow_from_json(workflow_to_json(page._capture_run_workflow()))
        original, = run_workflow(recipe, data_root=tmp_path, output_root=tmp_path / "before")
        print("R9 replay", asset, "before change", original.terminal.disposition.value)
        initial = sha256(target.read_bytes()).hexdigest()
        if asset == "mask":
            pixels = np.load(mask)
            pixels[17, 289] = True
            np.save(mask, pixels)
        elif asset == "primary":
            primary.write_bytes(primary.read_bytes() + b"\n")
            _repin(primary)
        else:
            content = json.loads(partner.read_bytes())
            content["validation"]["validation_frame_count"] += 1
            partner.write_bytes(json.dumps(content, sort_keys=True, separators=(",", ":")).encode())
            _repin(primary)
        changed = sha256(target.read_bytes()).hexdigest() != initial
        refusal = ""
        output = tmp_path / "after"
        try:
            result, = run_workflow(recipe, data_root=tmp_path, output_root=output)
            disposition = result.terminal.disposition.value
            refusal = str(result.terminal)
        except (OSError, RuntimeError, ValueError) as error:
            disposition = "refused"
            refusal = str(error)
        published = bool(list(output.rglob("*.nexus")))
        print("R9 replay", asset, "bytes changed", changed, "after change", disposition, "published", published,
              "reason", "" if disposition == "committed" else refusal)
    finally:
        _close(page, qapp)
    assert changed and original.terminal.disposition.value == "committed"
    assert disposition != "committed" and not published, f"replay accepted changed {asset} bytes"
    assert any(word in refusal.casefold() for word in ("identity", "changed", "mismatch", "digest"))


def test_rsm_replay_keeps_mixed_project_spellings_relocatable(qapp, tmp_path):
    project = tmp_path / "original"
    project.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(project, target_is_directory=True)
    except OSError:
        pytest.skip("this platform makes no folder symlink here")
    spec, locator, raw = _project_source(project, real_setup_pair(project))
    page = _page(qapp)
    try:
        _intent(page, alias, str(project / locator), spec)
        page.set_field("output_path", str(project / "finite"))
        page.set_field("mask_path", str(project / "mask.npy"))
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        output = project / "finite" / "beamline_scan-1_rsm.nexus"
        assert output.is_file(), page.run_bar.readinessLabel.full_text()
        first, original = _stored_projection(output, raw)
        recipe = workflow_from_json(workflow_to_json(page._capture_run_workflow()))
    finally:
        _close(page, qapp)

    # Both original spellings now refer to absent paths. Replay must use its
    # declared root for the source, calibration, mask, and fresh output.
    relocated = tmp_path / "relocated"
    project.rename(relocated)
    result, = run_workflow(recipe, data_root=relocated, output_root=relocated / "replay")
    assert result.terminal.disposition.value == "committed"
    assert _request_projection(result.request, relocated / raw.relative_to(project)) == original
    np.testing.assert_array_equal(result.payload.intensity, first.intensity)
    assert (relocated / "replay" / "finite" / output.name).is_file()


def test_rsm_append_recognizes_corrected_output_across_project_spellings(qapp, tmp_path):
    from tests.xdart.pages.test_rsm_page_gi import _set_row

    project = tmp_path / "original"
    project.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(project, target_is_directory=True)
    except OSError:
        pytest.skip("this platform makes no folder symlink here")
    spec, locator, raw = _project_source(project, real_setup_pair(project))
    # Use two poses with positive physical incidence in the recorded circle convention.
    spec.write_text(spec.read_text().replace("-1.2 .35 88", "-1.2 -.35 88").replace(".4 .55 89", ".4 -.55 89"))
    output = project / "finite" / "beamline_scan-1_rsm.nexus"
    page = _page(qapp)
    try:
        _intent(page, alias, str(project / locator), alias / spec.name)
        _set_row(page._gi_corrections.rows["footprint"], "Unbounded")
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        assert output.is_file(), page.run_bar.readinessLabel.full_text()
        first, original = _stored_projection(alias / "finite" / output.name, raw)
        footprint = json.loads(first.provenance_json)["plan"]["frame_corrections"]["gi_corrections"]
        assert footprint["footprint"]["model"] == "unbounded"
        original_inode = output.stat().st_ino

        page.set_field("project_root", str(project))
        page.set_field("output_path", str(project / "finite"))
        page.set_sources([str(spec)])
        page.set_field("geometry_path", str(alias / locator))
        page.run_bar.writeModeButton.click()
        assert page.run_bar.write_mode() == "Overwrite"
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        assert output.stat().st_ino != original_inode, page.run_bar.readinessLabel.full_text()
        second, replaced = _stored_projection(output, raw)
        assert replaced == original
        np.testing.assert_array_equal(second.intensity, first.intensity)
        revision = output.stat().st_ino, output.stat().st_mtime_ns, sha256(output.read_bytes()).hexdigest()

        page.set_field("project_root", str(alias))
        page.set_field("output_path", str(alias / "finite"))
        page.set_sources([str(alias / spec.name)])
        page.set_field("geometry_path", str(project / locator))
        page.run_bar.writeModeButton.click()
        assert page.run_bar.write_mode() == "Append"
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        assert "Up to date" in page.run_bar.readinessLabel.full_text()
        assert (output.stat().st_ino, output.stat().st_mtime_ns, sha256(output.read_bytes()).hexdigest()) == revision

        page.set_field("grid_h", "13")
        page.begin_run()
        _wait(page, qapp, lambda: not page.active())
        assert output.stat().st_ino != revision[0], page.run_bar.readinessLabel.full_text()
    finally:
        _close(page, qapp)


def test_rsm_live_keeps_the_observed_source_paths_through_a_project_alias(qapp, tmp_path):
    project = tmp_path / "original"
    project.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(project, target_is_directory=True)
    except OSError:
        pytest.skip("this platform makes no folder symlink here")
    spec, locator, raw = _project_source(project, real_setup_pair(project))
    (project / "live").mkdir()
    page = _page(qapp)
    try:
        _intent(page, alias, str(project / locator), alias / spec.name)
        page.set_field("output_path", str(alias / "live"))
        disable_preview(page)
        start_live(page)
        _ticks(page, qapp)
        output = project / "live" / "beamline_scan-1_rsm.nexus"
        wait_until(qapp, lambda: output.is_file() or bool(page._live_watcher._refusals))
        assert output.is_file(), [refusal.reason for refusal in page._live_watcher._refusals.values()]
        artifact, science = _stored_projection(output, raw)
        assert science == (SHAPE, ">i4", 8, 258, ANGLES, sha256((project / "mask.npy").read_bytes()).hexdigest())
        members = json.loads(artifact.provenance_json)["members"]
        assert [member["source_relative_path"] for member in members] == [spec.name]
        _stop_live(qapp, page)
    finally:
        _close(page, qapp)
