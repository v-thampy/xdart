from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from xrd_tools.analysis.rsm_operation import RSMFrameCorrections
from xrd_tools.analysis.rsm_values import (
    RSMFrameSelector,
    RSMScanMemberForm,
    RSMToolFormV2,
    bind_rsm_form_assets,
    prepare_rsm_tool_v2,
    rsm_tool_preset,
)
from xrd_tools.analysis.module_transaction import ModuleDisposition
from xrd_tools.analysis.rsm_geometry_asset import (
    CANONICAL_RSM_GEOMETRY_LOCATOR,
    install_canonical_rsm_geometry_asset,
    rsm_geometry_asset_input,
)
from xrd_tools.analysis.rsm_operation import run_rsm_operation_v2


_SPEC_SHA256 = "12e0d05219cb0309f7fb5f170c8fb12c507e7603dcd71b3954721d1b6e0c90b1"
_ASSET_SHA256 = "0f22b00363ff93fec7b97c7b5c31f8b8e389aac3aae334cbadbc213b629d9f84"
_FULL_MASK_SHA256 = "e68b20c4608f4bffd32162c1028eb859b27b2b871c7f793a80d0707a3fc481fc"
_CROPPED_MASK_SHA256 = "89278a1c10b2ce3c8789813e8e477a5d924e0e7cb1dfbe2879950e8e450caa93"
_UB = (
    (0.01216395927, -0.006505909096, -1.608423764),
    (1.60834664, 0.01390876234, 0.01210757889),
    (0.01385901527, -1.608409624, 0.006610666882),
)
_MEMBER_Q_BOUNDS = {
    42: (
        (0.9908804064994762, 1.058930535724079),
        (0.848903291069077, 1.068207580136568),
        (2.82039243020986, 3.1864330312948455),
    ),
    43: (
        (0.9991454998430791, 1.0507535379970891),
        (0.8498770429375965, 1.0673826805071531),
        (2.8230899655686454, 3.18407314269762),
    ),
}
_UNION_Q_BOUNDS = _MEMBER_Q_BOUNDS[42]
_SOURCE_FACTS = {
    42: (
        161,
        162,
        61_157_460,
        "af26ecce4cf2d9f2713ad16b20624b439e3d41b8106f89c642d40d6c7129828f",
    ),
    43: (
        61,
        61,
        23_171_460,
        "6a7d8b37cf8e2391ee9195888676acb8f97a3d7d1d8b9f867cae9cbb68d648be",
    ),
}
_SCIENCE = {
    ((43,), 40): {
        "axes": (
            "da4737e621a0f8624048f2599e9b9bda8abf06a4f2ad6c10c62eecd13c2e2255",
            "6a04b8310bf3ac8403ed23f137d6df7478afb92b1d35d9348313876cb642f4dd",
            "cd7a6d27a5525c9ca87644cb4137095ab5a2df9d216a49ef5d251491aecdabc8",
        ),
        "finite": 5_531,
        "intensity": "b0e649490cca1666cd2d9a3c922c866dbc90a525b85877dc4fbfd50d9d49af4a",
        "result": "cf6a65132669a6947d1da1770a47c9d086b5de7af9413c9334e06ecff6ed1854",
    },
    ((43,), 200): {
        "axes": (
            "fe508d5d7a8cb7689d96a055c551c05d90406aded84390e9a07d10b3b038294b",
            "5585548dfa6fed3b5d0e12cd9d7f4f692ccc6c8c3a69c7566772f6be79333557",
            "9600883671d49f607bcd9595660d34d35497d8d0c1fc35f7d5ce32aa1da4a607",
        ),
        "finite": 502_758,  # HOT-PIXEL-MASK-1229: raw [23, 442] masked
        "intensity": "75895eb8d11dd0f072105cd470d68be390632d2e01e90ac557e794e9fb1f58e8",
        "result": "133cdf64e2a8fe6a05f232bd0ef3ff1073ce08aeb24766f7c563d47b02bf4509",
    },
    ((42, 43), 40): {
        "axes": (
            "dfcd0ddf2e947f5c483c8371628258d2c02fd5bb2d10413666be211332aab5f7",
            "102192fdd44239f50d31a1fa7ee04ee041c060b0be1fd8275d67d3887595726c",
            "6690352299ea70b49b757e4a5df510fdeb949548d3521b97b0e71160b0d7badb",
        ),
        "finite": 12_777,
        "intensity": "56b7715a7828b6fcd97c8d15ccca7c3be7f63c140b52ff90202045a406a669e2",
        "result": "401099b9e6b09b0b70ef3916c0f413ce9c2e58ebb772010526ed7fae807f734d",
    },
    ((42, 43), 200): {
        "axes": (
            "88002ddc692445bf659e040e2b22b845c7b8c06e3bdf944a2b1948ae13a9d40c",
            "0e58e6173754569caf7948c71474d1e54a456c4628c685a67b6bc3cac965809e",
            "13d4d397f39a6cdf67d419a5fb60fed4cc873876131704c951c06f69603d47b0",
        ),
        "finite": 1_420_551,
        "intensity": "0eaaa2a91ee055ae72f4fb8a6365a2dd410f6a5269e849e9a15e2a3a99dcbf7b",
        "result": "48df593cbee3081418c3bb7257f919e06851db21684feb1632141c88ae1baeb8",
    },
}


def _data_root() -> Path:
    configured = os.environ.get("XDART_TEST_DATA")
    if not configured:
        pytest.skip("XDART_TEST_DATA is not configured")
    root = Path(configured) / "RSM"
    if not root.is_dir():
        pytest.skip("authenticated RSM test data is unavailable")
    return root


def test_scan18_saved_direct_beam_calibration_runs_on_the_exact_planned_grid(tmp_path):
    """Native October6 refusal: actual saved calibration, all 81 RAW frames, HKL 40³.

    The producer must emit the frozen NumPy grid exactly; strict validation and
    publication/readback remain part of this real-interface oracle.
    """
    from xrd_tools.analysis.rsm_geometry_asset import (
        rsm_calibration_geometry_input, rsm_effective_pixel_q_map,
    )
    from xrd_tools.analysis.rsm_operation import RSMImageConditioning, RSMNormalizationPolicy
    from xrd_tools.core.geometry.xu_runtime import xu_runtime_session
    from xrd_tools.rsm.gridding import StreamingGridder

    source = _data_root()
    pins = {
        "STO_align": _SPEC_SHA256,
        "direct_beam_scan1.json": "a471ae8592daee9bf68431a0aac2b4932df36cd913102286863f0adbadd309d0",
        "direct_beam_scan1.json.provenance.json": "08479bc194fbff0f4ab262001a7226175a2bd5b3a6e94c687c84939f353661a1",
        "direct_beam_scan1.xu.json": "5abc0726fca454117db9f237fbe2f2595f901e0fed4ddfb31062ae7c48067d67",
        "direct_beam_scan1.xu.json.provenance.json": "accc444e1b9a1117922d8a4abf919e7b5f80764ca9367758e004d7d9be6b7c73",
    }
    for name, digest in pins.items():
        if not (source / name).exists():
            pytest.skip("native scan18 saved calibration is unavailable")
        shutil.copy2(source / name, tmp_path / name)
        assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest
    images = tmp_path / "images"
    images.mkdir()
    stem = "b_thampy_STO_align_scan18_"
    raws = tuple(sorted((source / "images").glob(f"{stem}*.raw")))
    assert len(raws) == 81 and sum(path.stat().st_size for path in raws) == 30_768_660
    for path in raws:
        shutil.copy2(path, images / path.name)
    preset = rsm_tool_preset()
    member = RSMScanMemberForm(tmp_path / "STO_align", "18.1", images, stem,
        RSMFrameSelector(0, 80, 1), preset.detector_shape, preset.raw_dtype,
        preset.raw_header_skip, preset.motor_selectors)
    form = RSMToolFormV2(tmp_path, rsm_calibration_geometry_input("direct_beam_scan1.json"),
        (member,), RSMImageConditioning(0.0, None, None), RSMNormalizationPolicy.identity(),
        (40, 40, 40), preset.chunk_size, preset.max_frame_bytes, None,
        tmp_path / "native-scan18.nexus")
    request = prepare_rsm_tool_v2(form).request
    # Native kernel diagnostics identify any rounding disagreement before execution.
    with xu_runtime_session(request.plan.effective_geometry.runtime_requirements) as session:
        gridder = StreamingGridder(rsm_effective_pixel_q_map(request.plan.effective_geometry),
            request.plan.bins, runtime_session=session)
        gridder.set_bounds(*request.plan.common_grid.bounds)
        for name, axis, bounds in zip("HKL", (gridder._grid_raw.xaxis, gridder._grid_raw.yaxis,
            gridder._grid_raw.zaxis), request.plan.common_grid.bounds, strict=True):
            expected = np.linspace(*bounds, 40, dtype=np.float64)
            print(name, "bounds", bounds, "axis differences", np.flatnonzero(axis != expected),
                  "max difference", float(np.max(np.abs(axis - expected))))
    result = run_rsm_operation_v2(request)
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    assert result.payload.intensity.shape == (40, 40, 40)
    assert np.isfinite(result.payload.intensity).any()
    for (_name, axis), bounds in zip(result.payload.axes, request.plan.common_grid.bounds, strict=True):
        # Publication's existing frozen format is float32; science is validated
        # against the exact float64 plan before that projection is admitted.
        np.testing.assert_array_equal(axis, np.linspace(*bounds, 40, dtype=np.float64).astype(np.float32))


def _raw_manifest(paths: tuple[Path, ...]) -> str:
    rows = (
        f"{path.name}\0{path.stat().st_size}\0"
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}"
        for path in paths
    )
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def _array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def rsm_r2_project(tmp_path_factory) -> Path:
    source = _data_root()
    spec = source / "STO_align"
    assert spec.stat().st_size == 23_411_880
    assert hashlib.sha256(spec.read_bytes()).hexdigest() == _SPEC_SHA256
    project = tmp_path_factory.mktemp("rsm-r2-real-project")
    images = project / "images"
    images.mkdir()
    shutil.copy2(spec, project / spec.name)
    for scan_number, facts in _SOURCE_FACTS.items():
        frame_count, pdi_count, raw_bytes, manifest = facts
        stem = f"b_thampy_STO_align_scan{scan_number}_"
        raws = tuple(sorted((source / "images").glob(f"{stem}*.raw")))
        pdis = tuple(sorted((source / "images").glob(f"{stem}*.raw.pdi")))
        assert len(raws) == frame_count
        assert len(pdis) == pdi_count
        assert sum(path.stat().st_size for path in raws) == raw_bytes
        assert _raw_manifest(raws) == manifest
        for path in (*raws, *pdis):
            shutil.copy2(path, images / path.name)
    asset = install_canonical_rsm_geometry_asset(project_root=project)
    assert asset.raw_sha256 == _ASSET_SHA256
    assert not any(project.glob("*.nexus"))
    return project


def _form(
    project: Path,
    scans: tuple[int, ...],
    bins: int,
) -> RSMToolFormV2:
    preset = rsm_tool_preset()
    members = tuple(
        RSMScanMemberForm(
            project / "STO_align",
            f"{scan}.1",
            project / "images",
            f"b_thampy_STO_align_scan{scan}_",
            RSMFrameSelector(0, _SOURCE_FACTS[scan][0] - 1, 1),
            preset.detector_shape,
            preset.raw_dtype,
            preset.raw_header_skip,
            preset.motor_selectors,
        )
        for scan in scans
    )
    return RSMToolFormV2(
        project,
        rsm_geometry_asset_input(CANONICAL_RSM_GEOMETRY_LOCATOR),
        members,
        preset.conditioning,
        preset.normalization,
        (bins, bins, bins),
        preset.chunk_size,
        preset.max_frame_bytes,
        preset.max_chunk_bytes,
        project / f"rsm-r2-{'-'.join(str(item) for item in scans)}-{bins}.nexus",
        # the references were made before the solid angle and polarization (decision 5, on by default in the
        # form): every correction explicitly off, as row A (test_rsm_frame_corrections)
        corrections=RSMFrameCorrections(),
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("scans", "bins"),
    tuple(_SCIENCE),
    ids=("scan43-40", "scan43-200", "scan42-43-40", "scan42-43-200"),
)
def test_rsm_v2_matches_independent_authenticated_oracle(
    rsm_r2_project,
    scans,
    bins,
):
    expected = _SCIENCE[(scans, bins)]
    form = _form(rsm_r2_project, scans, bins)
    output = Path(form.output_path)
    assert not output.exists()
    try:
        prepared = prepare_rsm_tool_v2(form)
        request = prepared.request
        expected_frames = tuple(_SOURCE_FACTS[item][0] for item in scans)
        assert tuple(
            item.source_scan for item in request.preflight.members
        ) == tuple(f"{item}.1" for item in scans)
        assert tuple(
            len(item.contributions) for item in request.preflight.members
        ) == expected_frames
        assert tuple(
            item.energy_eV for item in request.preflight.members
        ) == (13_000.007,) * len(scans)
        assert tuple(item.ub for item in request.preflight.members) == (
            _UB,
        ) * len(scans)
        assert tuple(
            item.member_q_bounds for item in request.preflight.members
        ) == tuple(_MEMBER_Q_BOUNDS[item] for item in scans)
        expected_union = (
            _MEMBER_Q_BOUNDS[43] if scans == (43,) else _UNION_Q_BOUNDS
        )
        assert request.plan.common_grid.bounds == expected_union
        result = run_rsm_operation_v2(request)
        assert result.terminal.disposition is ModuleDisposition.COMMITTED
        assert result.payload is not None
        payload = result.payload
        assert payload.schema_version == 2
        assert payload.inspection.shape == (bins, bins, bins)
        assert payload.result_fingerprint == expected["result"]
        assert tuple(
            _array_sha256(axis) for _name, axis in payload.axes
        ) == expected["axes"]
        assert int(np.isfinite(payload.intensity).sum()) == expected["finite"]
        assert _array_sha256(payload.intensity) == expected["intensity"]
        assert payload.sigma is None
        assert payload.coverage is None
        assert payload.normalization is None
        attestation = json.loads(payload.execution_attestation_json)
        expected_chunks = 8 if scans == (43,) else 29
        assert attestation["selected_scan_count"] == len(scans)
        assert attestation["selected_frame_count"] == sum(expected_frames)
        assert attestation["science_chunk_count"] == expected_chunks
        assert attestation["q_release_check_chunk_count"] == expected_chunks
        assert attestation["frame_release_check_frame_count"] == sum(
            expected_frames
        )
        assert attestation["release_check_passed"] is True
        assert attestation["xu_runtime"]["restore_passed"] is True
        assert [item["ordinal"] for item in attestation["member_masks"]] == list(
            range(len(scans))
        )
        for item in attestation["member_masks"]:
            # HOT-PIXEL-MASK-1229: the stuck pixel raw [23, 442], hot in every frame of scans 42 and 43, which the
            # exact rule missed (test_the_new_rule_masks_the_stuck_pixel_alone)
            assert item["mask_policy"] == (
                "first-frames-hot-or-dead-pixels-v2"
            )
            assert item["full_shape"] == [195, 487]
            assert item["full_masked_pixel_count"] == 1
            assert item["full_raw_digest"] == _FULL_MASK_SHA256
            assert item["cropped_shape"] == [194, 486]
            assert item["cropped_masked_pixel_count"] == 1
            assert item["cropped_raw_digest"] == _CROPPED_MASK_SHA256
    finally:
        if output.exists():
            output.unlink()


@pytest.mark.slow
def test_the_default_on_scan_43_reference(rsm_r2_project):
    """Decision 5's corrections (solid angle on, polarization 0.99: the form's default) on scan 43 at 40³, pinned
    under the canonical asset's psic standard directions: on scan 43 they index the substrate (113) nearest
    (0.049 from (1 1 3), against 0.171 under the 17-2 record's reversals of mu and chi;
    test_rsm_calibration_geometry's physical row). The all-off reference (cf6a6513…) is kept beside it."""
    from dataclasses import replace

    default = RSMToolFormV2.__dataclass_fields__["corrections"].default
    assert default == RSMFrameCorrections(solid_angle=True, polarization_factor=0.99)
    form = replace(_form(rsm_r2_project, (43,), 40), corrections=default,
                   output_path=rsm_r2_project / "rsm-r2-43-40-default-on.nexus")
    try:
        result = run_rsm_operation_v2(prepare_rsm_tool_v2(form).request)
        assert result.terminal.disposition is ModuleDisposition.COMMITTED
        assert int(np.isfinite(result.payload.intensity).sum()) == 5531
        assert result.payload.result_fingerprint == (
            "b8fc3a8f88dab3ecb77bfc58977b32da5c63e11215fbefc53ee6a1788fa2da5b")
    finally:
        Path(form.output_path).unlink(missing_ok=True)


@pytest.mark.slow
@pytest.mark.parametrize(("scans", "bins"), tuple(_SCIENCE), ids=("scan43-40", "scan43-200", "scan42-43-40",
                                                                   "scan42-43-200"))
def test_the_new_rule_masks_the_stuck_pixel_alone(rsm_r2_project, scans, bins):
    """HOT-PIXEL-MASK-1229: on scans 42 and 43 the maintainer's rule masks raw [23, 442] (above 100 and ten times
    every neighbour in all of each scan's first frames, never twice the same value, so the exact rule missed it) and
    nothing else: each re-pinned reference is the masking-off map with that pixel masked by hand (Codex review 1,
    finding 6: the combined and 200³ re-pins as well as scan 43's 40³)."""
    from dataclasses import replace

    on = _form(rsm_r2_project, scans, bins)
    mask = np.zeros((195, 487), bool)
    mask[23, 442] = True
    np.save(rsm_r2_project / "stuck-pixel.npy", mask)
    by_hand = bind_rsm_form_assets(replace(
        on, conditioning=replace(on.conditioning, static_hot_threshold=None),
        corrections=replace(on.corrections, mask_path=str(rsm_r2_project / "stuck-pixel.npy")),
        output_path=Path(on.output_path).with_name(f"{Path(on.output_path).stem}-by-hand.nexus")))
    try:
        found = run_rsm_operation_v2(prepare_rsm_tool_v2(on).request).payload
        given = run_rsm_operation_v2(prepare_rsm_tool_v2(by_hand).request).payload
        masks = json.loads(found.execution_attestation_json)["member_masks"]
        assert [item["full_masked_pixel_count"] for item in masks] == [1] * len(scans)
        assert _array_sha256(found.intensity) == _SCIENCE[(scans, bins)]["intensity"]
        assert np.array_equal(found.intensity, given.intensity, equal_nan=True)
    finally:
        for path in (on.output_path, by_hand.output_path):
            Path(path).unlink(missing_ok=True)
