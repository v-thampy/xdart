from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil

import h5py
import numpy as np
import pytest

from xrd_tools.core.containers import IntegrationResult1D
from xrd_tools.io.image import read_image
from xrd_tools.io.image_source import ImageSourceKind, classify_image_source
from xrd_tools.io.analysis_artifact import (
    ANALYSIS_KIND_ATTR,
    ANALYSIS_SCHEMA_ATTR,
    ANALYSIS_SCHEMA_NAME,
    ANALYSIS_SCHEMA_VERSION_STITCH_NATIVE,
    ANALYSIS_SCHEMA_VERSION_V2,
    ANALYSIS_SCHEMA_VERSION_V3,
    AnalysisArtifactCleanupPending,
    AnalysisArtifactError,
    AnalysisArtifactInvalid,
    AnalysisArtifactKind,
    AnalysisArtifactOutputSnapshot,
    AnalysisArtifactOverwrite,
    AnalysisArtifactPayload,
    AnalysisArtifactProjectionInvalid,
    AnalysisArtifactReceipt,
    AnalysisArtifactResultProjection,
    AnalysisArtifactRequest,
    admit_analysis_artifact,
    analysis_execution_attestation_digest,
    canonical_analysis_provenance,
    inspect_analysis_artifact,
    project_analysis_artifact_result,
    read_analysis_artifact,
)
from xrd_tools.io.stitch_record import StitchedPattern, write_stitch_projection, write_stitch_record
from xrd_tools.io.nexus import (
    find_nexus_image_dataset,
    write_rsm,
)
from xrd_tools.io.output_transaction import (
    LeaseUnavailable,
    OutputTransactionCoordinator,
    TargetChanged,
    stream_terminal_object_revision,
)
from xrd_tools.io.processed_scan_id import (
    ProcessedXdartInputError,
    is_current_processed_xdart_path,
    require_raw_input,
)
from xrd_tools.rsm.volume import RSMVolume
from xrd_tools.rsm.coordinate_frame import RSMCoordinateFrame
from xrd_tools.sources.descriptor import describe_container
from xrd_tools.sources.probe import ProbeState


def test_analysis_artifact_types_are_public_lazy_io_exports():
    import xrd_tools.io as io_api

    assert io_api.AnalysisArtifactError is AnalysisArtifactError
    assert io_api.AnalysisArtifactOutputSnapshot is AnalysisArtifactOutputSnapshot
    assert io_api.AnalysisArtifactPayload is AnalysisArtifactPayload
    assert io_api.AnalysisArtifactResultProjection is AnalysisArtifactResultProjection
    assert io_api.project_analysis_artifact_result is project_analysis_artifact_result
    assert io_api.read_analysis_artifact is read_analysis_artifact
    assert "AnalysisArtifactError" in io_api.__all__
    assert "AnalysisArtifactOutputSnapshot" in io_api.__all__
    assert "AnalysisArtifactPayload" in io_api.__all__
    assert "AnalysisArtifactResultProjection" in io_api.__all__
    assert "project_analysis_artifact_result" in io_api.__all__
    assert "read_analysis_artifact" in io_api.__all__


def _digest(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _request(
    target: Path,
    kind: AnalysisArtifactKind,
    *,
    overwrite: AnalysisArtifactOverwrite = AnalysisArtifactOverwrite.CREATE_NEW,
) -> AnalysisArtifactRequest:
    return AnalysisArtifactRequest(
        target,
        kind,
        overwrite,
        _digest("request"),
        _digest("source"),
        _digest("plan"),
        _digest("provenance"),
        {"kind": kind.value, "nested": {"frames": [1, 2]}},
    )


def _execution_attestation(
    request_fingerprint: str,
    result_fingerprint: str,
    *,
    frame_count: int = 7,
) -> dict[str, object]:
    return {
        "schema_version": "analysis-execution-attestation-v1",
        "module_request_fingerprint": request_fingerprint,
        "result_projection_policy": "analysis_artifact_stored_le_f4_v1",
        "result_fingerprint": result_fingerprint,
        "selected_frame_count": frame_count,
        "release_check_frame_count": frame_count,
        "release_check_passed": True,
        "q_root_policy": "shared_ultimate_ndarray_root_weakref_v1",
        "xu_runtime": {
            "lock_policy": "shared_xrd_tools_xu_rlock_v1",
            "xrayutilities_distribution_version": "1.7.12",
            "xrayutilities_module_version": "1.7.12",
            "numpy_version": "2.5.1",
            "config_epsilon": 1e-8,
            "config_digits": 8,
            "nthreads_before": 0,
            "nthreads_effective": 1,
            "nthreads_restored": 0,
            "restore_passed": True,
        },
    }


def _rsm_execution_attestation(
    request_fingerprint: str,
    result_fingerprint: str,
) -> dict[str, object]:
    return {
        "schema_version": "rsm-execution-attestation-v1",
        "module_request_fingerprint": request_fingerprint,
        "result_projection_policy": "analysis_artifact_stored_le_f4_v1",
        "result_fingerprint": result_fingerprint,
        "geometry_asset_receipt_fingerprint": _digest("rsm-asset"),
        "effective_geometry_fingerprint": _digest("rsm-effective"),
        "common_grid_fingerprint": _digest("rsm-grid"),
        "selected_scan_count": 2,
        "selected_frame_count": 7,
        "science_chunk_count": 3,
        "q_release_check_chunk_count": 3,
        "frame_release_check_frame_count": 7,
        "release_check_passed": True,
        "member_masks": [
            {
                "ordinal": 0,
                "member_preflight_fingerprint": _digest("rsm-member-0"),
                "mask_policy": "none",
                "full_shape": [4, 5],
                "full_raw_digest": None,
                "full_masked_pixel_count": 0,
                "cropped_shape": [3, 4],
                "cropped_raw_digest": None,
                "cropped_masked_pixel_count": 0,
                "mask_receipt_fingerprint": _digest("rsm-mask-0"),
            },
            {
                "ordinal": 1,
                "member_preflight_fingerprint": _digest("rsm-member-1"),
                "mask_policy": "exact-all-selected-frames-static-hot-v1",
                "full_shape": [4, 5],
                "full_raw_digest": _digest("rsm-full-mask-1"),
                "full_masked_pixel_count": 3,
                "cropped_shape": [3, 4],
                "cropped_raw_digest": _digest("rsm-cropped-mask-1"),
                "cropped_masked_pixel_count": 2,
                "mask_receipt_fingerprint": _digest("rsm-mask-1"),
            },
        ],
        "xu_runtime": {
            "lock_policy": "shared_xrd_tools_xu_rlock_v1",
            "xrayutilities_distribution_version": "1.7.12",
            "xrayutilities_module_version": "1.7.12",
            "numpy_version": "2.5.1",
            "config_epsilon": 1e-8,
            "config_digits": 8,
            "nthreads_before": 0,
            "nthreads_effective": 1,
            "nthreads_restored": 0,
            "restore_passed": True,
        },
    }


def _rsm_frame_execution_attestation(
    request_fingerprint: str,
    result_fingerprint: str,
    frame: RSMCoordinateFrame,
) -> dict[str, object]:
    value = _rsm_execution_attestation(
        request_fingerprint,
        result_fingerprint,
    )
    value.update(
        {
            "schema_version": "rsm-execution-attestation-v2",
            "coordinate_frame": frame.value,
            "axis_names": list(frame.axis_names),
            "axis_units": list(frame.axis_units),
            "matrix_policy": frame.matrix_policy,
        }
    )
    return value


def _rsm_q_execution_attestation(
    request_fingerprint: str,
    result_fingerprint: str,
) -> dict[str, object]:
    return _rsm_frame_execution_attestation(
        request_fingerprint,
        result_fingerprint,
        RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU,
    )


def _rsm_frame_provenance(frame: RSMCoordinateFrame) -> dict[str, object]:
    return {
        "schema_version": "rsm-operation-v3-intent",
        "coordinate_frame": {
            "name": frame.value,
            "axis_names": list(frame.axis_names),
            "axis_units": list(frame.axis_units),
            "matrix_policy": frame.matrix_policy,
        },
    }


def _writer(request: AnalysisArtifactRequest):
    q = np.linspace(0.1, 2.0, 7)
    if request.kind is AnalysisArtifactKind.STITCH_1D:  # a stitched Int record
        value = StitchedPattern(q, "q_A^-1", np.linspace(1.0, 2.0, 7), np.linspace(0.1, 0.2, 7),
                                np.arange(1.0, 8.0), np.linspace(1.0, 2.0, 7))
        return lambda entry: write_stitch_record(entry, request.target, value)
    if request.kind is not AnalysisArtifactKind.RSM:  # a Stitch 2D is a native record (its own rows)
        raise ValueError("the generic artifact writer here is RSM's")
    volume = RSMVolume(
        h=np.linspace(-1, 1, 3),
        k=np.linspace(-2, 2, 4),
        l=np.linspace(0, 3, 5),
        intensity=np.arange(60, dtype=float).reshape(3, 4, 5),
    )
    return lambda entry: write_rsm(
        entry,
        volume,
        provenance=request.provenance_json,
        bounded_artifact=True,
    )


@pytest.mark.parametrize("kind", (AnalysisArtifactKind.STITCH_1D, AnalysisArtifactKind.RSM))
def test_standalone_artifact_roundtrip_is_exact_and_raw_negative(tmp_path, kind):
    request = _request(tmp_path / f"{kind.value}.nexus", kind)
    output = admit_analysis_artifact(
        request, coordinator=OutputTransactionCoordinator()
    )
    with pytest.raises(TypeError, match="not copyable"):
        copy.copy(output)
    with pytest.raises(TypeError, match="not copyable"):
        copy.deepcopy(output)
    receipt = output.publish(_writer(request))
    with pytest.raises(TypeError, match="not copyable"):
        copy.copy(receipt)
    with pytest.raises(TypeError, match="not copyable"):
        copy.deepcopy(receipt)
    with pytest.raises(TypeError, match="not serializable"):
        pickle.dumps(receipt)

    record = kind is AnalysisArtifactKind.STITCH_1D  # a stitched Int record (stitch_record)
    assert receipt.request is request
    assert receipt.inspection.kind is kind
    assert receipt.inspection.path == request.target
    assert receipt.inspection.group == ("integrated_1d" if record else kind.group)
    assert receipt.inspection.provenance_json == request.provenance_json
    assert receipt.inspection.request_fingerprint == request.request_fingerprint
    assert receipt.inspection.source_fingerprint == request.source_fingerprint
    assert receipt.inspection.plan_fingerprint == request.plan_fingerprint
    assert receipt.inspection.provenance_digest == request.provenance_digest
    assert stream_terminal_object_revision(receipt.terminal) is not None
    assert receipt.terminal.target == request.target
    assert output.snapshot.published
    assert not output.snapshot.slot_held
    assert output.snapshot.receipt is receipt
    assert inspect_analysis_artifact(request.target, expected_request=request).kind is kind
    payload = read_analysis_artifact(request.target, expected_receipt=receipt)
    assert payload.kind is kind
    assert payload.inspection == receipt.inspection
    assert payload.result_fingerprint == receipt.inspection.result_fingerprint
    assert payload.provenance_json == request.provenance_json
    assert tuple(name for name, _values in payload.axes) == {
        AnalysisArtifactKind.STITCH_1D: ("q",),
        AnalysisArtifactKind.RSM: ("h", "k", "l"),
    }[kind]
    assert payload.intensity.shape == receipt.inspection.shape
    assert (payload.sigma is not None) is receipt.inspection.has_sigma
    assert not payload.intensity.flags.writeable
    assert all(not values.flags.writeable for _name, values in payload.axes)
    assert payload.intensity is not payload.intensity
    with pytest.raises(ValueError, match="read-only"):
        payload.intensity.flat[0] = 0
    with pytest.raises(ValueError):
        payload.intensity.flags.writeable = True
    with pytest.raises(TypeError, match="not copyable"):
        copy.copy(payload)
    with pytest.raises(TypeError, match="not copyable"):
        copy.deepcopy(payload)
    with pytest.raises(TypeError, match="not serializable"):
        pickle.dumps(payload)
    np.testing.assert_array_equal(
        payload.axis(payload.axes[0][0]),
        payload.axes[0][1],
    )
    with pytest.raises(KeyError):
        payload.axis("missing")

    with h5py.File(request.target, "r") as handle:
        entry = handle["entry"]
        envelope = entry["stitch"] if record else entry
        assert bytes(envelope.attrs[ANALYSIS_SCHEMA_ATTR]).decode() == ANALYSIS_SCHEMA_NAME
        assert bytes(envelope.attrs[ANALYSIS_KIND_ATTR]).decode() == kind.value
        assert bytes(envelope.attrs["file_name"]).decode() == request.target
        assert bool({"integrated_1d", "integrated_2d"} & set(entry)) is record
    assert is_current_processed_xdart_path(request.target) is record
    with pytest.raises(ProcessedXdartInputError):
        require_raw_input(request.target)


def test_rsm_artifact_is_negative_at_every_raw_detector_front_door(tmp_path):
    request = _request(
        tmp_path / "rsm-front-door-negative.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    assert classify_image_source(request.target).kind is ImageSourceKind.UNKNOWN
    assert describe_container(request.target).state is ProbeState.INVALID
    with pytest.raises(ProcessedXdartInputError):
        find_nexus_image_dataset(request.target)
    with pytest.raises(ProcessedXdartInputError):
        read_image(request.target)


def test_result_fingerprint_is_scientific_and_storage_independent(tmp_path):
    q = np.linspace(0.1, 1.0, 7)
    intensity = np.linspace(2.0, 3.0, 7)
    sigma = np.linspace(0.1, 0.2, 7)

    def publish(
        label,
        *,
        radial=q,
        values=intensity,
        errors=sigma,
        unit="q_A^-1",
        compression=None,
    ):
        request = AnalysisArtifactRequest(
            tmp_path / f"fingerprint-{label}.nexus",
            AnalysisArtifactKind.STITCH_1D,
            AnalysisArtifactOverwrite.CREATE_NEW,
            _digest(f"request-{label}"),
            _digest(f"source-{label}"),
            _digest(f"plan-{label}"),
            _digest(f"provenance-{label}"),
            {"storage-label": label},
        )
        result = StitchedPattern(
            np.asarray(radial), unit, np.asarray(values), None if errors is None else np.asarray(errors),
            np.ones(len(radial)), np.ones(len(radial)),
        )
        return admit_analysis_artifact(
            request,
            coordinator=OutputTransactionCoordinator(),
        ).publish(
            lambda entry: write_stitch_record(entry, request.target, result)
        ).inspection.result_fingerprint

    # The framing is unchanged (a GI cut folds in only when present): this Stitch 1D science, without
    # diagnostics, keeps its pinned fingerprint.
    assert project_analysis_artifact_result(
        kind=AnalysisArtifactKind.STITCH_1D, axes=(("q", q),), axis_units=(("q", "q_A^-1"),),
        intensity=intensity, sigma=sigma, coverage=None, normalization=None,
    ).result_fingerprint == (
        "357e3a6c2b07dbdfa4a5a4f6865a8dee"
        "5b09dfb7ee6521a0f0cad77eb42c4fc7"
    )
    baseline = publish("baseline")
    assert baseline == project_analysis_artifact_result(
        kind=AnalysisArtifactKind.STITCH_1D, axes=(("q", q),), axis_units=(("q", "q_A^-1"),),
        intensity=intensity, sigma=sigma, coverage=np.ones(len(q)), normalization=np.ones(len(q)),
    ).result_fingerprint
    assert publish("same-again") == baseline  # another file, the same science

    changed_axis = q.copy()
    changed_axis[3] += 0.01
    changed_intensity = intensity.copy()
    changed_intensity[2] += 1.0
    changed_sigma = sigma.copy()
    changed_sigma[4] += 0.01
    variants = {
        publish("axis", radial=changed_axis),
        publish("unit", unit="2th_deg"),
        publish("intensity", values=changed_intensity),
        publish("sigma-absent", errors=None),
        publish("sigma-value", errors=changed_sigma),
    }
    assert baseline not in variants
    assert len(variants) == 5

    rsm_request = _request(
        tmp_path / "fingerprint-kind.nexus",
        AnalysisArtifactKind.RSM,
    )
    rsm = admit_analysis_artifact(
        rsm_request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(rsm_request))
    assert rsm.inspection.result_fingerprint != baseline


def test_public_result_projection_owns_exact_stored_bytes_and_fingerprint(tmp_path):
    q = np.linspace(0.1, 2.0, 7, dtype=np.float64)
    intensity = np.linspace(1.0, 2.0, 7, dtype=np.float64)
    intensity[3] = np.nan
    coverage = np.arange(7, dtype=np.float64)
    normalization = np.linspace(1.0, 7.0, 7, dtype=np.float64)
    projection = project_analysis_artifact_result(
        kind=AnalysisArtifactKind.STITCH_1D,
        axes=(("q", q),),
        axis_units=(("q", "q_A^-1"),),
        intensity=intensity,
        sigma=None,
        coverage=coverage,
        normalization=normalization,
    )
    assert projection.policy == "analysis_artifact_stored_le_f4_v1"
    for values in (
        projection.axes[0][1],
        projection.intensity,
        projection.coverage,
        projection.normalization,
    ):
        assert values.dtype == np.dtype("<f4")
        assert values.flags.c_contiguous
        assert values.flags.writeable is False
        with pytest.raises(ValueError, match="WRITEABLE|writable"):
            values.flags.writeable = True
    assert projection.intensity.view("<u4")[3] == np.uint32(0x7FC00000)
    q[:] = 99.0
    intensity[:] = 99.0
    assert projection.axes[0][1][0] != np.float32(99.0)
    assert np.isnan(projection.intensity[3])
    with pytest.raises(TypeError, match="not copyable"):
        copy.copy(projection)
    with pytest.raises(TypeError, match="not serializable"):
        pickle.dumps(projection)

    request = _request(tmp_path / "projected-fingerprint.nexus", AnalysisArtifactKind.STITCH_1D)
    receipt = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(
        lambda entry: write_stitch_projection(entry, request.target, projection)
    )
    assert receipt.inspection.result_fingerprint == projection.result_fingerprint


@pytest.mark.parametrize(
    "q,intensity",
    [
        (np.array([1.0, 1.0 + 1e-9]), np.ones(2)),
        (np.array([1.0, 2.0]), np.array([1.0, np.finfo(np.float64).max])),
        (np.array([1.0, 2.0]), np.array([1.0, np.inf])),
    ],
)
def test_public_result_projection_refuses_unstorable_science(q, intensity):
    with pytest.raises(
        AnalysisArtifactProjectionInvalid,
        match="increasing|overflow|nonfinite",
    ):
        project_analysis_artifact_result(
            kind=AnalysisArtifactKind.STITCH_1D,
            axes=(("q", q),),
            axis_units=(("q", "q_A^-1"),),
            intensity=intensity,
            sigma=None,
            coverage=None,
            normalization=None,
        )


@pytest.mark.parametrize(
    "coverage",
    [
        np.array([0.0, 1.5], dtype=np.float64),
        np.array([0.0, float(2**24 + 1)], dtype=np.float64),
        np.array([0.0, 0.5], dtype=np.float32),
        np.array([0.0, float(2**24 + 2)], dtype=np.float32),
        np.array([0, 2**24 + 1], dtype=np.int64),
        np.array([0.0, 0.5], dtype=np.float16),
    ],
)
def test_public_result_projection_refuses_inexact_stitch_counts(coverage):
    with pytest.raises(AnalysisArtifactProjectionInvalid, match="coverage"):
        project_analysis_artifact_result(
            kind=AnalysisArtifactKind.STITCH_1D,
            axes=(("q", np.array([1.0, 2.0])),),
            axis_units=(("q", "q_A^-1"),),
            intensity=np.ones(2),
            sigma=None,
            coverage=coverage,
            normalization=np.ones(2),
        )


def test_public_result_projection_matches_axis_unit_and_nan_storage_bounds():
    with pytest.raises(AnalysisArtifactProjectionInvalid, match="bounded"):
        project_analysis_artifact_result(
            kind=AnalysisArtifactKind.STITCH_1D,
            axes=(("q", np.linspace(0.0, 1.0, 1_000_001)),),
            axis_units=(("q", "q_A^-1"),),
            intensity=np.ones(1_000_001),
            sigma=None,
            coverage=None,
            normalization=None,
        )

    with pytest.raises(AnalysisArtifactProjectionInvalid, match="rows exceed"):
        project_analysis_artifact_result(
            kind=AnalysisArtifactKind.RSM,
            axes=(
                ("h", np.array([0.0])),
                ("k", np.arange(2049, dtype=np.float64)),
                ("l", np.arange(1024, dtype=np.float64)),
            ),
            axis_units=(("h", None), ("k", None), ("l", None)),
            intensity=np.ones((1, 2049, 1024), dtype=np.float32),
            sigma=None,
            coverage=None,
            normalization=None,
        )
    with pytest.raises(AnalysisArtifactProjectionInvalid, match="axes, units"):
        project_analysis_artifact_result(
            kind=AnalysisArtifactKind.STITCH_1D,
            axes=(("q", np.array([1.0, 2.0])),),
            axis_units=(("q", "u" * 4097),),
            intensity=np.ones(2),
            sigma=None,
            coverage=None,
            normalization=None,
        )
    with pytest.raises(AnalysisArtifactProjectionInvalid, match="axes, units"):
        project_analysis_artifact_result(
            kind=AnalysisArtifactKind.STITCH_1D,
            axes=(("q", np.array([1.0, 2.0])),),
            axis_units=(("q", "q_A^-1\x00"),),
            intensity=np.ones(2),
            sigma=None,
            coverage=None,
            normalization=None,
        )
    noncanonical_nan = np.array(
        [np.uint32(0x7FC01234), np.uint32(0x3F800000)], dtype="<u4"
    ).view("<f4")
    with pytest.raises(AnalysisArtifactProjectionInvalid, match="noncanonical"):
        project_analysis_artifact_result(
            kind=AnalysisArtifactKind.STITCH_1D,
            axes=(("q", np.array([1.0, 2.0])),),
            axis_units=(("q", "q_A^-1"),),
            intensity=noncanonical_nan,
            sigma=None,
            coverage=None,
            normalization=None,
        )


@pytest.mark.parametrize("kind", (AnalysisArtifactKind.STITCH_1D, AnalysisArtifactKind.RSM))
@pytest.mark.parametrize("malformation", ("partial", "null", "unknown", "wrong_kernel"))
def test_runtime_environment_extension_remains_closed(kind, malformation):
    request_fingerprint = _digest("runtime-environment-request")
    factory = (
        _execution_attestation
        if kind is AnalysisArtifactKind.STITCH_1D
        else _rsm_execution_attestation
    )
    value = factory(request_fingerprint, _digest("runtime-environment-result"))
    runtime = value["xu_runtime"]
    runtime.update(
        python_implementation="CPython", python_version="3.13.0",
        platform_system="Windows", platform_machine="AMD64",
    )
    analysis_execution_attestation_digest(kind, value, request_fingerprint=request_fingerprint)
    if malformation == "partial":
        del runtime["platform_machine"]
    elif malformation == "null":
        runtime["platform_machine"] = None
    elif malformation == "unknown":
        runtime["arbitrary_environment_claim"] = True
    else:
        runtime["xrayutilities_module_version"] = "future"
    with pytest.raises(ValueError, match="attestation contract is invalid"):
        analysis_execution_attestation_digest(kind, value, request_fingerprint=request_fingerprint)


@pytest.mark.parametrize("observed_environment", (False, True))
def test_analysis_artifact_v2_round_trip_binds_separate_execution_attestation(
    tmp_path,
    observed_environment,
):
    projection = project_analysis_artifact_result(
        kind=AnalysisArtifactKind.STITCH_1D,
        axes=(("q", np.linspace(0.1, 2.0, 7)),),
        axis_units=(("q", "q_A^-1"),),
        intensity=np.linspace(1.0, 2.0, 7),
        sigma=None,
        coverage=np.arange(1, 8, dtype=np.float64),
        normalization=np.linspace(1.0, 7.0, 7),
    )
    request_fingerprint = _digest("v2-request")
    attestation = _execution_attestation(
        request_fingerprint,
        projection.result_fingerprint,
    )
    if observed_environment:
        from xrd_tools.core.geometry.xu_runtime import xu_runtime_session

        with xu_runtime_session() as runtime:
            pass
        attestation["xu_runtime"] = runtime.execution_record.to_attestation()
    attestation_digest = analysis_execution_attestation_digest(
        AnalysisArtifactKind.STITCH_1D,
        attestation,
        request_fingerprint=request_fingerprint,
    )
    request = AnalysisArtifactRequest(
        tmp_path / "artifact-v2.nexus",
        AnalysisArtifactKind.STITCH_1D,
        AnalysisArtifactOverwrite.CREATE_NEW,
        request_fingerprint,
        _digest("v2-source"),
        _digest("v2-plan"),
        _digest("v2-provenance"),
        {"schema_version": "stitch-operation-v2-xu-intent"},
        schema_version=ANALYSIS_SCHEMA_VERSION_V2,
        execution_attestation_digest=attestation_digest,
        execution_attestation=attestation,
    )
    receipt = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(
        lambda entry: write_stitch_projection(entry, request.target, projection)
    )
    assert receipt.inspection.schema_version == ANALYSIS_SCHEMA_VERSION_V2
    assert receipt.inspection.execution_attestation_digest == attestation_digest
    assert (
        receipt.inspection.execution_attestation_json
        == request.execution_attestation_json
    )
    payload = read_analysis_artifact(request.target, expected_receipt=receipt)
    assert payload.schema_version == ANALYSIS_SCHEMA_VERSION_V2
    assert payload.execution_attestation_digest == attestation_digest
    assert payload.execution_attestation_json == request.execution_attestation_json
    assert payload.result_fingerprint == projection.result_fingerprint
    with h5py.File(request.target, "r") as handle:
        envelope = handle["entry/stitch"]
        assert int(envelope.attrs["ssrl_schema_version"]) == 2
        assert set(envelope) == {
            "coverage",
            "normalization",
            "provenance_json",
            "execution_attestation_json",
        }
        assert (
            bytes(envelope.attrs["execution_attestation_digest"]).decode()
            == attestation_digest
        )


@pytest.mark.parametrize("observed_environment", (False, True))
def test_analysis_artifact_v2_rsm_round_trip_is_a_closed_exact_branch(
    tmp_path,
    observed_environment,
    *, target=None,
):
    projection = project_analysis_artifact_result(
        kind=AnalysisArtifactKind.RSM,
        axes=(
            ("h", np.linspace(-1.0, 1.0, 3)),
            ("k", np.linspace(-2.0, 2.0, 4)),
            ("l", np.linspace(0.0, 3.0, 5)),
        ),
        axis_units=(("h", None), ("k", None), ("l", None)),
        intensity=np.arange(60, dtype=np.float64).reshape(3, 4, 5),
        sigma=None,
        coverage=None,
        normalization=None,
    )
    request_fingerprint = _digest("rsm-v2-request")
    attestation = _rsm_execution_attestation(
        request_fingerprint,
        projection.result_fingerprint,
    )
    if observed_environment:
        from xrd_tools.core.geometry.xu_runtime import xu_runtime_session

        with xu_runtime_session() as runtime:
            pass
        attestation["xu_runtime"] = runtime.execution_record.to_attestation()
    attestation_digest = analysis_execution_attestation_digest(
        AnalysisArtifactKind.RSM,
        attestation,
        request_fingerprint=request_fingerprint,
    )
    request = AnalysisArtifactRequest(
        tmp_path / "rsm-artifact-v2.nexus" if target is None else target,
        AnalysisArtifactKind.RSM,
        AnalysisArtifactOverwrite.CREATE_NEW,
        request_fingerprint,
        _digest("rsm-v2-source-group"),
        _digest("rsm-v2-plan"),
        _digest("rsm-v2-provenance"),
        {"schema_version": "rsm-operation-v2-intent"},
        schema_version=ANALYSIS_SCHEMA_VERSION_V2,
        execution_attestation_digest=attestation_digest,
        execution_attestation=attestation,
    )
    receipt = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(
        lambda entry: write_rsm(
            entry,
            result_projection=projection,
            provenance=request.provenance_json,
            bounded_artifact=True,
        )
    )
    payload = read_analysis_artifact(request.target, expected_receipt=receipt)
    assert payload.kind is AnalysisArtifactKind.RSM
    assert payload.schema_version == ANALYSIS_SCHEMA_VERSION_V2
    assert payload.execution_attestation_digest == attestation_digest
    assert payload.execution_attestation_json == request.execution_attestation_json
    assert payload.result_fingerprint == projection.result_fingerprint
    assert payload.inspection.axis_units == (
        ("h", None),
        ("k", None),
        ("l", None),
    )
    assert payload.sigma is None
    assert payload.coverage is None
    assert payload.normalization is None
    with h5py.File(request.target, "r") as handle:
        entry = handle["entry"]
        result = entry["rsm"]
        assert set(entry) == {
            "provenance_json",
            "execution_attestation_json",
            "rsm",
        }
        assert set(result) == {"h", "k", "l", "intensity", "provenance_json"}
        assert all(len(result[name].attrs) == 0 for name in ("h", "k", "l"))


def test_analysis_artifact_v2_frame_aware_hkl_binds_provenance_and_attestation(
    tmp_path,
):
    frame = RSMCoordinateFrame.HKL
    projection = project_analysis_artifact_result(
        kind=AnalysisArtifactKind.RSM,
        axes=(
            ("h", np.linspace(-1.0, 1.0, 3)),
            ("k", np.linspace(-2.0, 2.0, 4)),
            ("l", np.linspace(0.0, 3.0, 5)),
        ),
        axis_units=tuple(zip(frame.axis_names, frame.axis_units, strict=True)),
        intensity=np.arange(60, dtype=np.float64).reshape(3, 4, 5),
        sigma=None,
        coverage=None,
        normalization=None,
    )
    request_fingerprint = _digest("rsm-v2-frame-aware-hkl-request")
    attestation = _rsm_frame_execution_attestation(
        request_fingerprint,
        projection.result_fingerprint,
        frame,
    )
    attestation_digest = analysis_execution_attestation_digest(
        AnalysisArtifactKind.RSM,
        attestation,
        request_fingerprint=request_fingerprint,
    )
    provenance = _rsm_frame_provenance(frame)
    request = AnalysisArtifactRequest(
        tmp_path / "rsm-artifact-v2-frame-aware-hkl.nexus",
        AnalysisArtifactKind.RSM,
        AnalysisArtifactOverwrite.CREATE_NEW,
        request_fingerprint,
        _digest("rsm-v2-frame-aware-hkl-source"),
        _digest("rsm-v2-frame-aware-hkl-plan"),
        _digest("rsm-v2-frame-aware-hkl-provenance"),
        provenance,
        schema_version=ANALYSIS_SCHEMA_VERSION_V2,
        execution_attestation_digest=attestation_digest,
        execution_attestation=attestation,
    )
    receipt = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(
        lambda entry: write_rsm(
            entry,
            result_projection=projection,
            provenance=request.provenance_json,
            bounded_artifact=True,
        )
    )
    payload = read_analysis_artifact(request.target, expected_receipt=receipt)
    assert payload.schema_version == ANALYSIS_SCHEMA_VERSION_V2
    assert json.loads(payload.execution_attestation_json) == attestation

    mismatched = copy.deepcopy(provenance)
    mismatched["coordinate_frame"]["matrix_policy"] = (
        "authenticated-source-ub-f8-v2"
    )
    with pytest.raises(
        ValueError,
        match="frame provenance and attestation disagree",
    ):
        AnalysisArtifactRequest(
            tmp_path / "refused-rsm-v2-frame-aware-hkl.nexus",
            AnalysisArtifactKind.RSM,
            AnalysisArtifactOverwrite.CREATE_NEW,
            request_fingerprint,
            _digest("rsm-v2-frame-aware-hkl-source"),
            _digest("rsm-v2-frame-aware-hkl-plan"),
            _digest("rsm-v2-frame-aware-hkl-provenance"),
            mismatched,
            schema_version=ANALYSIS_SCHEMA_VERSION_V2,
            execution_attestation_digest=attestation_digest,
            execution_attestation=attestation,
        )

    mismatched_json = canonical_analysis_provenance(mismatched)
    assert len(mismatched_json) == len(request.provenance_json)
    with h5py.File(request.target, "r+") as handle:
        handle["entry/provenance_json"][()] = np.bytes_(
            mismatched_json.encode("utf-8")
        )
        handle["entry/rsm/provenance_json"][()] = np.bytes_(
            mismatched_json.encode("utf-8")
        )
    with pytest.raises(
        AnalysisArtifactInvalid,
        match="frame provenance and attestation disagree",
    ):
        inspect_analysis_artifact(request.target)


def test_analysis_artifact_v3_cartesian_q_round_trip_is_a_closed_exact_branch(
    tmp_path,
):
    frame = RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU
    projection = project_analysis_artifact_result(
        kind=AnalysisArtifactKind.RSM,
        axes=(
            ("qx", np.linspace(-1.0, 1.0, 3)),
            ("qy", np.linspace(-2.0, 2.0, 4)),
            ("qz", np.linspace(0.0, 3.0, 5)),
        ),
        axis_units=tuple(
            zip(frame.axis_names, frame.axis_units, strict=True)
        ),
        intensity=np.arange(60, dtype=np.float64).reshape(3, 4, 5),
        sigma=None,
        coverage=None,
        normalization=None,
    )
    request_fingerprint = _digest("rsm-v3-q-request")
    attestation = _rsm_q_execution_attestation(
        request_fingerprint,
        projection.result_fingerprint,
    )
    attestation_digest = analysis_execution_attestation_digest(
        AnalysisArtifactKind.RSM,
        attestation,
        request_fingerprint=request_fingerprint,
    )
    provenance = {
        "schema_version": "rsm-operation-v3-intent",
        "coordinate_frame": {
            "name": frame.value,
            "axis_names": list(frame.axis_names),
            "axis_units": list(frame.axis_units),
            "matrix_policy": frame.matrix_policy,
        },
    }
    request = AnalysisArtifactRequest(
        tmp_path / "rsm-artifact-v3-q.nexus",
        AnalysisArtifactKind.RSM,
        AnalysisArtifactOverwrite.CREATE_NEW,
        request_fingerprint,
        _digest("rsm-v3-q-source-group"),
        _digest("rsm-v3-q-plan"),
        _digest("rsm-v3-q-provenance"),
        provenance,
        schema_version=ANALYSIS_SCHEMA_VERSION_V3,
        execution_attestation_digest=attestation_digest,
        execution_attestation=attestation,
    )
    receipt = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(
        lambda entry: write_rsm(
            entry,
            result_projection=projection,
            provenance=request.provenance_json,
            bounded_artifact=True,
            coordinate_frame=frame,
        )
    )
    payload = read_analysis_artifact(request.target, expected_receipt=receipt)
    assert payload.kind is AnalysisArtifactKind.RSM
    assert payload.schema_version == ANALYSIS_SCHEMA_VERSION_V3
    assert payload.execution_attestation_digest == attestation_digest
    assert payload.result_fingerprint == projection.result_fingerprint
    assert payload.inspection.axis_units == (
        ("qx", "q_A^-1"),
        ("qy", "q_A^-1"),
        ("qz", "q_A^-1"),
    )
    with h5py.File(request.target, "r") as handle:
        entry = handle["entry"]
        result = entry["rsm"]
        assert int(entry.attrs["ssrl_schema_version"]) == 3
        assert result.attrs["coordinate_frame"] == b"q_sample_cartesian_xu"
        assert tuple(result.attrs["axes"]) == (b"qx", b"qy", b"qz")
        assert set(result) == {
            "qx",
            "qy",
            "qz",
            "intensity",
            "provenance_json",
        }
        assert all(
            result[name].attrs["units"] == b"q_A^-1"
            for name in frame.axis_names
        )


@pytest.mark.parametrize(
    "tamper",
    (
        "coordinate-frame",
        "axis-order",
        "axis-unit",
        "provenance-matrix-policy",
        "attestation-matrix-policy",
    ),
)
def test_analysis_artifact_v3_cartesian_q_rejects_frame_tampering(
    tmp_path,
    tamper,
):
    frame = RSMCoordinateFrame.Q_SAMPLE_CARTESIAN_XU
    projection = project_analysis_artifact_result(
        kind=AnalysisArtifactKind.RSM,
        axes=tuple(
            (name, np.linspace(index, index + 1.0, size))
            for index, (name, size) in enumerate(
                zip(frame.axis_names, (3, 4, 5), strict=True)
            )
        ),
        axis_units=tuple(zip(frame.axis_names, frame.axis_units, strict=True)),
        intensity=np.arange(60, dtype=np.float64).reshape(3, 4, 5),
        sigma=None,
        coverage=None,
        normalization=None,
    )
    request_fingerprint = _digest(f"rsm-v3-q-tamper-{tamper}")
    attestation = _rsm_q_execution_attestation(
        request_fingerprint,
        projection.result_fingerprint,
    )
    attestation_digest = analysis_execution_attestation_digest(
        AnalysisArtifactKind.RSM,
        attestation,
        request_fingerprint=request_fingerprint,
    )
    provenance = _rsm_frame_provenance(frame)
    request = AnalysisArtifactRequest(
        tmp_path / f"rsm-artifact-v3-q-{tamper}.nexus",
        AnalysisArtifactKind.RSM,
        AnalysisArtifactOverwrite.CREATE_NEW,
        request_fingerprint,
        _digest(f"rsm-v3-q-source-{tamper}"),
        _digest(f"rsm-v3-q-plan-{tamper}"),
        _digest(f"rsm-v3-q-provenance-{tamper}"),
        provenance,
        schema_version=ANALYSIS_SCHEMA_VERSION_V3,
        execution_attestation_digest=attestation_digest,
        execution_attestation=attestation,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(
        lambda entry: write_rsm(
            entry,
            result_projection=projection,
            provenance=request.provenance_json,
            bounded_artifact=True,
            coordinate_frame=frame,
        )
    )

    with h5py.File(request.target, "r+") as handle:
        entry = handle["entry"]
        result = entry["rsm"]
        if tamper == "coordinate-frame":
            result.attrs["coordinate_frame"] = np.bytes_(
                b"q_sample_cartesian_xv"
            )
        elif tamper == "axis-order":
            result.attrs["axes"] = np.asarray((b"qy", b"qx", b"qz"))
        elif tamper == "axis-unit":
            result["qx"].attrs["units"] = np.bytes_(b"q_A^-2")
        elif tamper == "provenance-matrix-policy":
            mutated = copy.deepcopy(provenance)
            mutated["coordinate_frame"]["matrix_policy"] = (
                "explicit-identity-ub-f8-v2"
            )
            text = canonical_analysis_provenance(mutated)
            assert len(text) == len(request.provenance_json)
            entry["provenance_json"][()] = np.bytes_(text.encode("utf-8"))
            result["provenance_json"][()] = np.bytes_(text.encode("utf-8"))
        else:
            mutated = copy.deepcopy(attestation)
            mutated["matrix_policy"] = "explicit-identity-ub-f8-v2"
            text = json.dumps(
                mutated,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            assert len(text) == len(request.execution_attestation_json)
            entry["execution_attestation_json"][()] = np.bytes_(
                text.encode("utf-8")
            )
    with pytest.raises(AnalysisArtifactInvalid):
        inspect_analysis_artifact(request.target)


def test_analysis_artifact_rsm_versions_refuse_cross_frame_attestations(tmp_path):
    result_fingerprint = _digest("rsm-cross-version-result")
    request_fingerprint = _digest("rsm-cross-version-request")
    hkl = _rsm_execution_attestation(request_fingerprint, result_fingerprint)
    cartesian_q = _rsm_q_execution_attestation(
        request_fingerprint,
        result_fingerprint,
    )
    hkl_digest = analysis_execution_attestation_digest(
        AnalysisArtifactKind.RSM,
        hkl,
        request_fingerprint=request_fingerprint,
    )
    q_digest = analysis_execution_attestation_digest(
        AnalysisArtifactKind.RSM,
        cartesian_q,
        request_fingerprint=request_fingerprint,
    )
    common = (
        AnalysisArtifactKind.RSM,
        AnalysisArtifactOverwrite.CREATE_NEW,
        request_fingerprint,
        _digest("rsm-cross-version-source"),
        _digest("rsm-cross-version-plan"),
        _digest("rsm-cross-version-provenance"),
        {},
    )
    with pytest.raises(ValueError, match="HKL contract"):
        AnalysisArtifactRequest(
            tmp_path / "v2-with-q.nexus",
            *common,
            schema_version=ANALYSIS_SCHEMA_VERSION_V2,
            execution_attestation_digest=q_digest,
            execution_attestation=cartesian_q,
        )
    with pytest.raises(ValueError, match="frame contract"):
        AnalysisArtifactRequest(
            tmp_path / "v3-with-hkl.nexus",
            *common,
            schema_version=ANALYSIS_SCHEMA_VERSION_V3,
            execution_attestation_digest=hkl_digest,
            execution_attestation=hkl,
        )


@pytest.mark.parametrize(
    "tamper",
    (
        "extra-key",
        "bool-count",
        "release-count",
        "q-count",
        "mask-order",
        "none-digest",
        "static-digest",
        "cropped-shape",
    ),
)
def test_rsm_execution_attestation_refuses_intrinsic_forgery(tamper):
    request_fingerprint = _digest(f"rsm-attestation-{tamper}")
    value = _rsm_execution_attestation(
        request_fingerprint,
        _digest("rsm-attested-result"),
    )
    if tamper == "extra-key":
        value["foreign"] = True
    elif tamper == "bool-count":
        value["selected_scan_count"] = True
    elif tamper == "release-count":
        value["frame_release_check_frame_count"] = 6
    elif tamper == "q-count":
        value["q_release_check_chunk_count"] = 2
    elif tamper == "mask-order":
        value["member_masks"].reverse()
    elif tamper == "none-digest":
        value["member_masks"][0]["full_raw_digest"] = _digest("forged-none")
    elif tamper == "static-digest":
        value["member_masks"][1]["cropped_raw_digest"] = None
    else:
        value["member_masks"][1]["cropped_shape"] = [5, 4]
    with pytest.raises(ValueError, match="attestation contract"):
        analysis_execution_attestation_digest(
            AnalysisArtifactKind.RSM,
            value,
            request_fingerprint=request_fingerprint,
        )


@pytest.mark.parametrize(
    "unit,sigma,diagnostics",
    [
        ("not_q_A^-1", None, True),
        ("q_A^-1", np.linspace(0.1, 0.2, 7), True),
        ("q_A^-1", None, False),
    ],
)
def test_analysis_artifact_v2_refuses_non_xu_result_schema(
    tmp_path,
    unit,
    sigma,
    diagnostics,
):
    projection = project_analysis_artifact_result(
        kind=AnalysisArtifactKind.STITCH_1D,
        axes=(("q", np.linspace(0.1, 2.0, 7)),),
        axis_units=(("q", unit),),
        intensity=np.linspace(1.0, 2.0, 7),
        sigma=sigma,
        coverage=(np.arange(7, dtype=np.float64) if diagnostics else None),
        normalization=(
            np.linspace(1.0, 7.0, 7) if diagnostics else None
        ),
    )
    request_fingerprint = _digest(
        f"v2-invalid-result-{unit}-{sigma is not None}-{diagnostics}"
    )
    attestation = _execution_attestation(
        request_fingerprint,
        projection.result_fingerprint,
    )
    attestation_digest = analysis_execution_attestation_digest(
        AnalysisArtifactKind.STITCH_1D,
        attestation,
        request_fingerprint=request_fingerprint,
    )
    target = tmp_path / (
        f"v2-invalid-result-{sigma is not None}-{diagnostics}.nexus"
    )
    request = AnalysisArtifactRequest(
        target,
        AnalysisArtifactKind.STITCH_1D,
        AnalysisArtifactOverwrite.CREATE_NEW,
        request_fingerprint,
        _digest("v2-invalid-source"),
        _digest("v2-invalid-plan"),
        _digest("v2-invalid-provenance"),
        {"schema_version": "stitch-operation-v2-xu-intent"},
        schema_version=ANALYSIS_SCHEMA_VERSION_V2,
        execution_attestation_digest=attestation_digest,
        execution_attestation=attestation,
    )
    with pytest.raises((AnalysisArtifactInvalid, ValueError),
                       match="exact XU Stitch" if diagnostics else "coverage and normalization"):
        admit_analysis_artifact(
            request,
            coordinator=OutputTransactionCoordinator(),
        ).publish(
            lambda entry: write_stitch_projection(entry, request.target, projection)
        )
    assert not target.exists()


def test_analysis_artifact_versions_refuse_cross_version_attestation_members(
    tmp_path,
):
    request = _request(tmp_path / "artifact-v1-exact.nexus", AnalysisArtifactKind.STITCH_1D)
    receipt = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    assert receipt.inspection.schema_version == 1
    with h5py.File(request.target, "r+") as handle:
        handle["entry/stitch"].create_dataset(
            "execution_attestation_json", data=np.bytes_(b"{}")
        )
    with pytest.raises(AnalysisArtifactInvalid, match="unknown stitch graph"):
        inspect_analysis_artifact(request.target)

    with pytest.raises(ValueError, match="v1 cannot carry"):
        AnalysisArtifactRequest(
            tmp_path / "invalid-v1.nexus",
            AnalysisArtifactKind.STITCH_1D,
            AnalysisArtifactOverwrite.CREATE_NEW,
            _digest("invalid-v1-request"),
            _digest("invalid-v1-source"),
            _digest("invalid-v1-plan"),
            _digest("invalid-v1-provenance"),
            {},
            execution_attestation_digest=_digest("invalid-v1-attestation"),
            execution_attestation={},
        )


def test_analysis_artifact_v2_refuses_padded_attestation_digest_attribute(
    tmp_path,
):
    projection = project_analysis_artifact_result(
        kind=AnalysisArtifactKind.STITCH_1D,
        axes=(("q", np.linspace(0.1, 2.0, 7)),),
        axis_units=(("q", "q_A^-1"),),
        intensity=np.linspace(1.0, 2.0, 7),
        sigma=None,
        coverage=np.arange(1, 8, dtype=np.float64),
        normalization=np.linspace(1.0, 7.0, 7),
    )
    request_fingerprint = _digest("v2-padded-request")
    attestation = _execution_attestation(
        request_fingerprint,
        projection.result_fingerprint,
    )
    attestation_digest = analysis_execution_attestation_digest(
        AnalysisArtifactKind.STITCH_1D,
        attestation,
        request_fingerprint=request_fingerprint,
    )
    request = AnalysisArtifactRequest(
        tmp_path / "artifact-v2-padded-digest.nexus",
        AnalysisArtifactKind.STITCH_1D,
        AnalysisArtifactOverwrite.CREATE_NEW,
        request_fingerprint,
        _digest("v2-padded-source"),
        _digest("v2-padded-plan"),
        _digest("v2-padded-provenance"),
        {"schema_version": "stitch-operation-v2-xu-intent"},
        schema_version=ANALYSIS_SCHEMA_VERSION_V2,
        execution_attestation_digest=attestation_digest,
        execution_attestation=attestation,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(
        lambda entry: write_stitch_projection(entry, request.target, projection)
    )
    with h5py.File(request.target, "r+") as handle:
        entry = handle["entry/stitch"]
        del entry.attrs["execution_attestation_digest"]
        entry.attrs.create(
            "execution_attestation_digest",
            np.array(attestation_digest.encode("utf-8"), dtype="S65"),
        )
    with pytest.raises(AnalysisArtifactInvalid, match="exact digest text"):
        inspect_analysis_artifact(request.target)


def test_stitch_diagnostics_round_trip_and_bind_result_fingerprint(tmp_path):
    q = np.linspace(0.1, 2.0, 7)
    value = IntegrationResult1D(q, np.linspace(1.0, 2.0, 7), None, "q_A^-1")
    coverage = np.linspace(0.0, 6.0, 7)
    normalization = np.linspace(1.0, 7.0, 7)

    def publish(label, coverage_values, normalization_values):
        request = _request(
            tmp_path / f"diagnostics-{label}.nexus",
            AnalysisArtifactKind.STITCH_1D,
        )
        receipt = admit_analysis_artifact(
            request,
            coordinator=OutputTransactionCoordinator(),
        ).publish(
            lambda entry: write_stitch_record(entry, request.target, StitchedPattern(
                value.radial, value.unit, value.intensity, None, coverage_values, normalization_values))
        )
        return receipt, read_analysis_artifact(
            request.target,
            expected_receipt=receipt,
        )

    receipt, payload = publish("baseline", coverage, normalization)
    assert receipt.inspection.has_stitch_diagnostics is True
    np.testing.assert_allclose(payload.coverage, coverage.astype(np.float32))
    np.testing.assert_allclose(
        payload.normalization,
        normalization.astype(np.float32),
    )
    assert payload.coverage.flags.writeable is False
    assert payload.normalization.flags.writeable is False

    changed_coverage = coverage.copy()
    changed_coverage[2] += 1.0
    changed_normalization = normalization.copy()
    changed_normalization[3] += 1.0
    coverage_receipt, _ = publish(
        "coverage",
        changed_coverage,
        normalization,
    )
    normalization_receipt, _ = publish(
        "normalization",
        coverage,
        changed_normalization,
    )
    assert coverage_receipt.inspection.result_fingerprint != (
        receipt.inspection.result_fingerprint
    )
    assert normalization_receipt.inspection.result_fingerprint != (
        receipt.inspection.result_fingerprint
    )

    with h5py.File(tmp_path / "unpaired.h5", "w") as handle:
        entry = handle.create_group("entry")
        with pytest.raises(ValueError, match="coverage and normalization"):
            write_stitch_record(entry, tmp_path / "unpaired.nexus", StitchedPattern(
                value.radial, value.unit, value.intensity, None, coverage, None))
def test_bounded_writer_refuses_unbounded_inputs_before_hdf_mutation(tmp_path):
    volume = RSMVolume(
        h=np.linspace(-1, 1, 3),
        k=np.linspace(-2, 2, 4),
        l=np.linspace(0, 3, 5),
        intensity=np.arange(60, dtype=float).reshape(3, 4, 5),
    )
    path = tmp_path / "bounded-writer.h5"
    with h5py.File(path, "w") as handle:
        entry = handle.create_group("entry")
        with pytest.raises(TypeError, match="exact nonempty string"):
            write_rsm(entry, volume, provenance={"not": "canonical text"}, bounded_artifact=True)
        assert tuple(entry) == ()
        with pytest.raises(ValueError, match="bounded artifact size"):
            write_rsm(entry, volume, provenance="x" * ((1 << 20) + 1), bounded_artifact=True)
        assert tuple(entry) == ()
        source = tmp_path / "frame.tif"
        source.write_bytes(b"raw")
        with pytest.raises(ValueError, match="unbound"):
            write_rsm(entry, volume, provenance="{}", bounded_artifact=True, source_base=tmp_path,
                      frame_records=[{"frame_index": 1, "source_path": source, "source_frame_index": 0}])
        assert tuple(entry) == ()


def test_canonical_provenance_stops_oversized_structure_during_freeze():
    with pytest.raises(ValueError, match="bounded input size"):
        canonical_analysis_provenance({"many": [None] * 300_000})


def test_create_new_refuses_collision_and_replace_is_atomic(tmp_path):
    target = tmp_path / "replace.nexus"
    initial = _request(target, AnalysisArtifactKind.STITCH_1D)
    previous = admit_analysis_artifact(initial).publish(_writer(initial))
    with pytest.raises(FileExistsError):
        admit_analysis_artifact(
            _request(target, AnalysisArtifactKind.STITCH_1D),
            coordinator=OutputTransactionCoordinator(),
        )
    request = _request(
        target,
        AnalysisArtifactKind.STITCH_1D,
        overwrite=AnalysisArtifactOverwrite.REPLACE,
    )
    receipt = admit_analysis_artifact(
        request, coordinator=OutputTransactionCoordinator()
    ).publish(_writer(request))
    assert receipt.terminal.inode != previous.terminal.inode
    assert inspect_analysis_artifact(target).kind is AnalysisArtifactKind.STITCH_1D


@pytest.mark.parametrize("prior", ("arbitrary", "damaged", "other_kind"))
def test_replace_refuses_unrecognized_or_different_analysis_kind(tmp_path, prior):
    target = tmp_path / "protected.nexus"
    if prior == "arbitrary":
        target.write_bytes(b"raw or unrelated operator file")
    else:
        kind = AnalysisArtifactKind.RSM if prior == "other_kind" else AnalysisArtifactKind.STITCH_1D
        initial = _request(target, kind)
        admit_analysis_artifact(initial).publish(_writer(initial))
        if prior == "damaged":
            with h5py.File(target, "r+") as handle:
                handle["entry/stitch"].attrs[ANALYSIS_SCHEMA_ATTR] = "damaged"
    before = target.read_bytes()
    request = _request(target, AnalysisArtifactKind.STITCH_1D, overwrite=AnalysisArtifactOverwrite.REPLACE)
    with pytest.raises(AnalysisArtifactInvalid):
        admit_analysis_artifact(request)
    assert target.read_bytes() == before
    assert not tuple(tmp_path.glob(".*xdart-*"))


@pytest.mark.parametrize("kind", (AnalysisArtifactKind.STITCH_1D, AnalysisArtifactKind.RSM))
def test_replace_admits_the_existing_result_from_its_header_alone(tmp_path, monkeypatch, kind):
    """G8c (Codex's RSM stage-2 review, question 2): Replace checks the existing result's kind and identity from
    its envelope and never reads its volume, curves or provenance (processed outputs are regenerable,
    architecture invariant 12); the header admission reads the same identity the strict one does."""
    from xrd_tools.io import analysis_artifact
    from xrd_tools.io.analysis_artifact import inspect_analysis_artifact_header

    target = tmp_path / "prior.nexus"
    initial = _request(target, kind)
    admit_analysis_artifact(initial).publish(_writer(initial))
    strict = inspect_analysis_artifact(target, expected_kind=kind)
    header = inspect_analysis_artifact_header(target, expected_kind=kind)
    assert (header.path, header.kind) == (strict.path, kind)
    assert [getattr(header, name) for name in ("request_fingerprint", "source_fingerprint", "plan_fingerprint",
                                                 "provenance_digest")] == [
        getattr(strict, name) for name in ("request_fingerprint", "source_fingerprint", "plan_fingerprint",
                                           "provenance_digest")]
    reads = []
    for name in ("inspect_analysis_artifact", "read_analysis_artifact", "_inspect_stitch_record",
                 "_read_stitch_record", "_read_scalar_text"):
        original = getattr(analysis_artifact, name)
        monkeypatch.setattr(analysis_artifact, name,
                            lambda *args, _name=name, _original=original, **kwargs: (
                                reads.append(_name), _original(*args, **kwargs))[1])
    replacement = _request(target, kind, overwrite=AnalysisArtifactOverwrite.REPLACE)
    output = admit_analysis_artifact(replacement)
    assert reads == []  # the old result's header only
    monkeypatch.undo()
    output.publish(_writer(replacement))
    assert inspect_analysis_artifact(target, expected_request=replacement).path == str(target)


def test_an_output_refusal_names_a_foreign_or_other_kind_file_and_passes_its_own(tmp_path):
    """G8c (Codex's RSM stage-2 review, question 1): what a Preview refuses at an output before any work is
    what Replace refuses there; no file, the output's own kind, or its older Stitch layout pass."""
    from xrd_tools.io.analysis_artifact import analysis_output_refusal

    target = tmp_path / "out.nexus"
    assert analysis_output_refusal(target, AnalysisArtifactKind.RSM) is None
    target.write_bytes(b"an operator's own file")
    refusal = analysis_output_refusal(target, AnalysisArtifactKind.RSM)
    assert refusal.startswith("out.nexus is not an RSM result that Replace can overwrite (")
    assert refusal.endswith("): choose another output, or move that file")
    target.unlink()
    initial = _request(target, AnalysisArtifactKind.RSM)
    admit_analysis_artifact(initial).publish(_writer(initial))
    assert analysis_output_refusal(target, AnalysisArtifactKind.RSM) is None
    assert analysis_output_refusal(target, AnalysisArtifactKind.STITCH_1D) == (
        "out.nexus is not a Stitch 1D result that Replace can overwrite (analysis artifact is a rsm result, "
        "not stitch-1d): choose another output, or move that file")
    with h5py.File(target, "r+") as handle:  # a Stitch 1D result in the layout before Stitch records
        handle["entry"].attrs[ANALYSIS_KIND_ATTR] = np.bytes_(b"stitch-1d")
    assert analysis_output_refusal(target, AnalysisArtifactKind.STITCH_1D) is None
    assert "it is an older stitch-1d result" in analysis_output_refusal(target, AnalysisArtifactKind.STITCH_2D)
    assert "it is an older stitch-1d result" in analysis_output_refusal(target, AnalysisArtifactKind.RSM)


@pytest.mark.parametrize("alias", ("same_path", "symlink", "hardlink"))
def test_replace_refuses_selected_input_alias_before_content_recognition(tmp_path, alias):
    from xrd_tools.io.output_safety import OutputCollisionError

    source = tmp_path / "source.nexus"
    source.write_bytes(b"protected raw or geometry input")
    target = source if alias == "same_path" else tmp_path / "output.nexus"
    if alias == "symlink":
        target.symlink_to(source)
    elif alias == "hardlink":
        os.link(source, target)
    request = _request(target, AnalysisArtifactKind.STITCH_1D, overwrite=AnalysisArtifactOverwrite.REPLACE)
    with pytest.raises(OutputCollisionError):
        admit_analysis_artifact(request, protected_inputs=(source,))
    assert source.read_bytes() == b"protected raw or geometry input"
    assert os.path.samefile(target, source)


@pytest.mark.parametrize("moment", ("before_writer", "prepublish"))
def test_repeat_refuses_input_retargeted_after_admission(tmp_path, moment):
    from xrd_tools.io.output_safety import OutputCollisionError

    target = tmp_path / "prior.nexus"
    initial = _request(target, AnalysisArtifactKind.STITCH_1D)
    admit_analysis_artifact(initial).publish(_writer(initial))
    prior = target.read_bytes()
    source = tmp_path / "selected-input.nexus"
    source.write_bytes(b"selected input")
    request = _request(target, initial.kind, overwrite=AnalysisArtifactOverwrite.REPLACE)
    output = admit_analysis_artifact(request, protected_inputs=(source,))

    def retarget():
        source.unlink()
        source.symlink_to(target)

    if moment == "before_writer":
        retarget()
    with pytest.raises(OutputCollisionError):
        output.publish(_writer(request), prepublish=retarget if moment == "prepublish" else None)
    assert target.read_bytes() == prior
    assert source.samefile(target)
    assert not output.snapshot.slot_held


def test_create_new_uses_the_admitted_snapshot_not_a_racy_precheck(
    tmp_path,
    monkeypatch,
):
    target = tmp_path / "raced-create-new.nexus"
    coordinator = OutputTransactionCoordinator()
    real_hold = coordinator.hold_target

    def appear_before_admission(*args, **kwargs):
        target.write_bytes(b"foreign arrival")
        return real_hold(*args, **kwargs)

    monkeypatch.setattr(coordinator, "hold_target", appear_before_admission)
    with pytest.raises(FileExistsError):
        admit_analysis_artifact(
            _request(target, AnalysisArtifactKind.STITCH_1D),
            coordinator=coordinator,
        )
    assert target.read_bytes() == b"foreign arrival"


def test_repeat_keeps_prior_visible_through_candidate_validation(tmp_path):
    target = tmp_path / "visible.nexus"
    initial = _request(target, AnalysisArtifactKind.STITCH_1D)
    admit_analysis_artifact(initial).publish(_writer(initial))
    prior = target.read_bytes()
    request = _request(target, initial.kind, overwrite=AnalysisArtifactOverwrite.REPLACE)
    output = admit_analysis_artifact(request)
    observed = []

    def writer(entry):
        observed.append(target.read_bytes())
        _writer(request)(entry)
        observed.append(target.read_bytes())

    result = output.publish(writer, prepublish=lambda: observed.append(target.read_bytes()))
    assert observed == [prior, prior, prior]
    assert result.request is request
    assert output.snapshot.published and not output.snapshot.slot_held
    assert not tuple(tmp_path.glob(".*xdart-*"))


def test_failed_writer_retains_actual_document_until_close_retry(tmp_path, monkeypatch):
    target = tmp_path / "close.nexus"
    initial = _request(target, AnalysisArtifactKind.STITCH_1D)
    admit_analysis_artifact(initial).publish(_writer(initial))
    prior = target.read_bytes()
    request = _request(target, initial.kind, overwrite=AnalysisArtifactOverwrite.REPLACE)
    coordinator = OutputTransactionCoordinator()
    output = admit_analysis_artifact(request, coordinator=coordinator)
    real_close = h5py.File.close
    held = []
    writes = []
    blocked = True

    def fail_owned_close(handle):
        if blocked and held and handle is held[0]:
            raise OSError("actual document close fault")
        return real_close(handle)

    def writer(entry):
        writes.append(1)
        held.append(output._publication.document)
        _writer(request)(entry)
        raise ValueError("writer failure")

    monkeypatch.setattr(h5py.File, "close", fail_owned_close)
    with pytest.raises(AnalysisArtifactCleanupPending) as pending:
        output.publish(writer)
    assert isinstance(pending.value.__cause__, ValueError)
    assert output.snapshot.close_pending and output.snapshot.slot_held
    assert not output.snapshot.published and held[0].id.valid
    assert output._publication.document is held[0]
    assert target.read_bytes() == prior
    with pytest.raises(LeaseUnavailable):
        admit_analysis_artifact(request, coordinator=coordinator)
    blocked = False
    settled = output.retry_cleanup()
    assert not settled.close_pending and not settled.slot_held
    assert not held[0].id.valid and writes == [1]
    assert target.read_bytes() == prior
    assert not tuple(tmp_path.glob(".*xdart-*"))


def test_untouched_abort_releases_normalized_target_lease(tmp_path):
    coordinator = OutputTransactionCoordinator()
    target = tmp_path / "leased.nexus"
    first = admit_analysis_artifact(
        _request(target, AnalysisArtifactKind.STITCH_1D),
        coordinator=coordinator,
    )
    alias = tmp_path / "nested" / ".." / target.name
    with pytest.raises(LeaseUnavailable):
        admit_analysis_artifact(
            _request(alias, AnalysisArtifactKind.STITCH_1D),
            coordinator=coordinator,
        )
    retired = first.abort()
    assert not retired.published and not retired.close_pending
    assert not retired.slot_held
    replacement = admit_analysis_artifact(
        _request(alias, AnalysisArtifactKind.STITCH_1D),
        coordinator=coordinator,
    )
    final = replacement.abort()
    assert not final.published and not final.close_pending
    assert not final.slot_held


def test_target_appearance_after_admission_refuses_and_releases(tmp_path):
    target = tmp_path / "post-admission-arrival.nexus"
    request = _request(target, AnalysisArtifactKind.STITCH_1D)
    output = admit_analysis_artifact(request, coordinator=OutputTransactionCoordinator())
    target.write_bytes(b"foreign after admission")
    writes = []
    with pytest.raises(TargetChanged, match="before writing"):
        output.publish(lambda entry: writes.append(entry))
    assert writes == []
    assert target.read_bytes() == b"foreign after admission"
    assert not output.snapshot.published
    assert not output.snapshot.slot_held
    assert not output.snapshot.retryable
    assert output.retry_cleanup() == output.snapshot
    assert target.read_bytes() == b"foreign after admission"


@pytest.mark.parametrize("prior", (None, b"exact prior"))
def test_writer_or_readback_failure_rolls_back_and_releases(tmp_path, prior):
    target = tmp_path / "rollback.nexus"
    if prior is not None:
        initial = _request(target, AnalysisArtifactKind.RSM)
        admit_analysis_artifact(initial).publish(_writer(initial))
        prior = target.read_bytes()
    request = _request(
        target,
        AnalysisArtifactKind.RSM,
        overwrite=(
            AnalysisArtifactOverwrite.REPLACE
            if prior is not None
            else AnalysisArtifactOverwrite.CREATE_NEW
        ),
    )
    output = admit_analysis_artifact(
        request, coordinator=OutputTransactionCoordinator()
    )

    def wrong_kind(entry):  # a complete result that reads back as another kind
        _writer(request)(entry)
        del entry.attrs[ANALYSIS_KIND_ATTR]
        entry.attrs.create(ANALYSIS_KIND_ATTR, np.bytes_(AnalysisArtifactKind.STITCH_1D.value.encode()))

    with pytest.raises(AnalysisArtifactInvalid):
        output.publish(wrong_kind)
    assert (target.read_bytes() if target.exists() else None) == prior
    assert not output.snapshot.published and not output.snapshot.close_pending
    assert not output.snapshot.slot_held
    assert not tuple(tmp_path.glob(".*xdart-*"))


def test_provenance_is_canonical_bounded_and_strict():
    left = canonical_analysis_provenance({"b": [2, 3], "a": 1})
    right = canonical_analysis_provenance({"a": 1, "b": (2, 3)})
    assert left == right == '{"a":1,"b":[2,3]}'
    with pytest.raises(TypeError):
        canonical_analysis_provenance({1: "bad"})
    with pytest.raises(ValueError):
        canonical_analysis_provenance({"bad": float("nan")})
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError):
        canonical_analysis_provenance({"bad": cyclic})
    nested: object = 0
    for _ in range(63):
        nested = [nested]
    assert canonical_analysis_provenance({"nested": nested})
    nested = [nested]
    with pytest.raises(ValueError, match="nesting"):
        canonical_analysis_provenance({"nested": nested})


def test_strict_admission_rejects_indirect_or_ambiguous_result_graph(tmp_path):
    request = _request(tmp_path / "strict.nexus", AnalysisArtifactKind.STITCH_1D)
    output = admit_analysis_artifact(
        request, coordinator=OutputTransactionCoordinator()
    )

    def ambiguous(entry):
        _writer(request)(entry)
        entry["rsm"] = h5py.SoftLink("/entry/stitched_1d")

    with pytest.raises(AnalysisArtifactInvalid):
        output.publish(ambiguous)
    assert not Path(request.target).exists()


def test_marker_only_and_historical_result_groups_are_never_raw(tmp_path):
    cases = [("marker.nexus", True, None)] + [
        (f"historical-{group}.nexus", False, group)
        for group in ("stitched_1d", "stitched_2d", "rsm")
    ]
    for name, marker, group in cases:
        path = tmp_path / name
        with h5py.File(path, "w") as handle:
            entry = handle.create_group("entry")
            if marker:
                entry.attrs[ANALYSIS_SCHEMA_ATTR] = ANALYSIS_SCHEMA_NAME
            if group:
                entry.create_group(group)
        with pytest.raises(ProcessedXdartInputError):
            require_raw_input(path)


def test_transient_final_readback_retries_without_writer_replay(
    tmp_path,
    monkeypatch,
):
    import xrd_tools.io.analysis_artifact as artifact_api

    request = _request(
        tmp_path / "readback-retry.nexus",
        AnalysisArtifactKind.STITCH_1D,
    )
    output = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    )
    # The post-rename revision check fails once (NEXT-1210-VERIFY-ONCE B-1: the public file is no longer
    # inspected a second time, so this row's failure moved from that inspection to the check replacing it).
    from xrd_tools.io import output_transaction

    real_revision = output_transaction.capture_target_revision
    failed = []
    writes = []

    def fail_final_once(path, *args, **kwargs):
        if Path(path) == Path(request.target) and not failed:
            failed.append("final")
            raise OSError("post-rename revision transient")
        return real_revision(path, *args, **kwargs)

    def write_once(entry):
        writes.append("writer")
        _writer(request)(entry)

    monkeypatch.setattr(artifact_api, "_post_rename_revision", fail_final_once, raising=False)
    with pytest.raises(AnalysisArtifactCleanupPending):
        output.publish(write_once)
    assert output.snapshot.published
    assert output.snapshot.receipt is None
    assert not output.snapshot.slot_held

    recovered = output.retry_cleanup()
    assert recovered.receipt is not None
    assert not recovered.slot_held
    assert writes == ["writer"]


def test_committed_readback_retry_refuses_changed_target(tmp_path, monkeypatch):
    import xrd_tools.io.analysis_artifact as artifact_api

    request = _request(
        tmp_path / "changed-before-readback-retry.nexus",
        AnalysisArtifactKind.STITCH_1D,
    )
    output = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    )
    # The post-rename revision check fails once (NEXT-1210-VERIFY-ONCE B-1: the public file is no longer
    # inspected a second time, so this row's failure moved from that inspection to the check replacing it).
    from xrd_tools.io import output_transaction

    real_revision = output_transaction.capture_target_revision
    failed = []

    def fail_final_once(path, *args, **kwargs):
        if Path(path) == Path(request.target) and not failed:
            failed.append("final")
            raise OSError("post-rename revision transient")
        return real_revision(path, *args, **kwargs)

    monkeypatch.setattr(artifact_api, "_post_rename_revision", fail_final_once, raising=False)
    with pytest.raises(AnalysisArtifactCleanupPending):
        output.publish(_writer(request))
    assert output.snapshot.published
    assert output.snapshot.receipt is None
    Path(request.target).write_bytes(b"foreign committed occupant")
    with pytest.raises(AnalysisArtifactCleanupPending) as pending:
        output.retry_cleanup()
    assert pending.value.snapshot.receipt is None
    assert not pending.value.snapshot.slot_held
    assert Path(request.target).read_bytes() == b"foreign committed occupant"


def test_detached_inspection_refuses_path_replacement_during_read(
    tmp_path,
    monkeypatch,
):
    import xrd_tools.io.analysis_artifact as artifact_api

    request = _request(
        tmp_path / "detached-read-race.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    foreign = tmp_path / "foreign-replacement.nexus"
    foreign.write_bytes(b"foreign")
    real_axis = artifact_api._axis
    replaced = []

    def replace_during_axis(group, name):
        values = real_axis(group, name)
        if not replaced:
            replaced.append(name)
            os.replace(foreign, request.target)
        return values

    monkeypatch.setattr(artifact_api, "_axis", replace_during_axis)
    with pytest.raises(AnalysisArtifactInvalid, match="changed during"):
        inspect_analysis_artifact(request.target)
    assert Path(request.target).read_bytes() == b"foreign"


def test_payload_reader_refuses_path_replacement_during_materialization(
    tmp_path,
    monkeypatch,
):
    import xrd_tools.io.analysis_artifact as artifact_api

    request = _request(
        tmp_path / "payload-read-race.nexus",
        AnalysisArtifactKind.RSM,
    )
    receipt = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    foreign = tmp_path / "foreign-payload-replacement.nexus"
    foreign.write_bytes(b"foreign")
    real_materialize = artifact_api._materialize_bounded_values
    replaced = []

    def replace_during_materialization(dataset):
        values = real_materialize(dataset)
        if not replaced:
            replaced.append(dataset.name)
            os.replace(foreign, request.target)
        return values

    monkeypatch.setattr(
        artifact_api,
        "_materialize_bounded_values",
        replace_during_materialization,
    )
    with pytest.raises(AnalysisArtifactInvalid, match="changed during payload"):
        read_analysis_artifact(request.target, expected_receipt=receipt)
    assert replaced == ["/entry/rsm/intensity"]
    assert Path(request.target).read_bytes() == b"foreign"


def test_detached_inspection_binds_the_opened_hdf_handle_during_symlink_swap(
    tmp_path,
    monkeypatch,
):
    import xrd_tools.io.analysis_artifact as artifact_api

    request = _request(
        tmp_path / "symlink-source-a.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    source_a = Path(request.target)
    source_b = tmp_path / "symlink-source-b.nexus"
    shutil.copy2(source_a, source_b)
    alias = tmp_path / "switched-link.nexus"
    alias.symlink_to(source_a)
    for source in (source_a, source_b):
        with h5py.File(source, "r+") as handle:
            entry = handle["entry"]
            del entry.attrs["file_name"]
            entry.attrs.create(
                "file_name",
                np.bytes_(str(alias).encode("utf-8")),
            )
    with h5py.File(source_b, "r+") as handle:
        handle["entry/rsm/intensity"][1] += 10.0

    baseline = inspect_analysis_artifact(alias)
    real_file = artifact_api.h5py.File

    def switch_only_while_opening(path, mode="r", *args, **kwargs):
        if Path(path) == alias and mode == "r":
            alias.unlink()
            alias.symlink_to(source_b)
            opened = real_file(path, mode, *args, **kwargs)
            alias.unlink()
            alias.symlink_to(source_a)
            return opened
        return real_file(path, mode, *args, **kwargs)

    monkeypatch.setattr(artifact_api.h5py, "File", switch_only_while_opening)
    with pytest.raises(AnalysisArtifactInvalid, match="changed while opening"):
        inspect_analysis_artifact(alias)
    assert alias.stat().st_ino == baseline.storage_revision[1]


@pytest.mark.parametrize("kind", ("oversized", "directory"))
def test_detached_inspection_refuses_nonregular_or_oversized_storage(
    tmp_path,
    kind,
):
    path = tmp_path / f"{kind}.nexus"
    if kind == "directory":
        path.mkdir()
    else:
        with path.open("wb") as handle:
            handle.truncate((1 << 30) + 1)
    with pytest.raises(AnalysisArtifactInvalid, match="regular bounded file"):
        inspect_analysis_artifact(path)


def test_expected_request_requires_exact_path_and_consistent_kind(tmp_path):
    request = _request(
        tmp_path / "exact-request-path.nexus",
        AnalysisArtifactKind.STITCH_1D,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    alias = tmp_path / "hard-link-alias.nexus"
    os.link(request.target, alias)
    with pytest.raises(AnalysisArtifactInvalid, match="path does not match"):
        inspect_analysis_artifact(alias, expected_request=request)
    with pytest.raises(AnalysisArtifactInvalid, match="path does not match"):
        read_analysis_artifact(alias, expected_request=request)
    with pytest.raises(ValueError, match="conflicts"):
        inspect_analysis_artifact(
            request.target,
            expected_request=request,
            expected_kind=AnalysisArtifactKind.RSM,
        )
    other_request = _request(
        tmp_path / "other-receipt.nexus",
        AnalysisArtifactKind.RSM,
    )
    receipt = admit_analysis_artifact(
        other_request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(other_request))
    with pytest.raises(ValueError, match="conflicts"):
        read_analysis_artifact(
            request.target,
            expected_request=request,
            expected_receipt=receipt,
        )


@pytest.mark.parametrize(
    "tamper",
    (
        "signal",
        "axes",
        "extra",
        "file-name",
        "axis-cap",
        "result-attr",
        "h-attr",
        "intensity-attr",
    ),
)
def test_detached_admission_rejects_nonexact_schema(tmp_path, tamper):
    request = _request(
        tmp_path / f"strict-{tamper}.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    with h5py.File(request.target, "r+") as handle:
        entry = handle["entry"]
        result = entry["rsm"]
        if tamper == "signal":
            result.attrs["signal"] = "h"
        elif tamper == "axes":
            result.attrs["axes"] = ["wrong"]
        elif tamper == "extra":
            result.create_dataset("foreign", data=np.ones(1, dtype=np.float32))
        elif tamper == "file-name":
            entry.attrs["file_name"] = str(tmp_path / "foreign.nexus")
        elif tamper == "result-attr":
            result.attrs["foreign"] = 1
        elif tamper == "h-attr":
            result["h"].attrs["foreign"] = 1
        elif tamper == "intensity-attr":
            result["intensity"].attrs["foreign"] = 1
        else:
            del result["h"]
            result.create_dataset("h", shape=(1_000_001,), dtype=np.float32)
    with pytest.raises(AnalysisArtifactInvalid):
        inspect_analysis_artifact(request.target)


@pytest.mark.parametrize(
    "tamper",
    (
        "decreasing-axis",
        "float64-intensity",
        "infinite-intensity",
        "all-nan-intensity",
        "wrong-sigma-shape",
        "result-element-cap",
        "contiguous-row-cap",
    ),
)
def test_detached_admission_enforces_numeric_schema_bounds(tmp_path, tamper):
    kind = AnalysisArtifactKind.RSM
    request = _request(tmp_path / f"numeric-{tamper}.nexus", kind)
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    with h5py.File(request.target, "r+") as handle:
        result = handle[f"entry/{kind.group}"]
        if tamper == "decreasing-axis":
            values = result["h"][()]
            values[2] = values[1] - 0.01
            result["h"][...] = values
        elif tamper == "float64-intensity":
            values = result["intensity"][()].astype(np.float64)
            del result["intensity"]
            result.create_dataset("intensity", data=values)
        elif tamper == "infinite-intensity":
            result["intensity"][1] = np.inf
        elif tamper == "all-nan-intensity":
            result["intensity"][...] = np.nan
        elif tamper == "wrong-sigma-shape":
            if "sigma" in result:
                del result["sigma"]
            result.create_dataset(
                "sigma",
                data=np.ones(6, dtype=np.float32),
            )
        else:
            shape = (
                (401, 401, 400)
                if tamper == "result-element-cap"
                else (2, 2049, 1024)
            )
            for name, length in zip(("h", "k", "l"), shape, strict=True):
                del result[name]
                result.create_dataset(
                    name,
                    data=np.arange(length, dtype=np.float32),
                )
            del result["intensity"]
            options = (
                {"chunks": (1, 1, shape[2]), "fillvalue": 0.0}
                if tamper == "result-element-cap"
                else {"fillvalue": 0.0}
            )
            result.create_dataset(
                "intensity",
                shape=shape,
                dtype=np.float32,
                **options,
            )
    with pytest.raises(AnalysisArtifactInvalid):
        inspect_analysis_artifact(request.target)


def test_detached_admission_rejects_vlen_schema_attribute_before_read(tmp_path):
    request = _request(
        tmp_path / "vlen-attribute.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    with h5py.File(request.target, "r+") as handle:
        entry = handle["entry"]
        del entry.attrs[ANALYSIS_KIND_ATTR]
        entry.attrs[ANALYSIS_KIND_ATTR] = request.kind.value
    with pytest.raises(AnalysisArtifactInvalid, match="bounded fixed text"):
        inspect_analysis_artifact(request.target)


@pytest.mark.parametrize(
    "tamper",
    ("kind-opaque", "axes-opaque", "provenance-opaque", "version-enum"),
)
def test_detached_admission_requires_exact_hdf5_type_classes(tmp_path, tamper):
    request = _request(
        tmp_path / f"hdf-type-{tamper}.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    with h5py.File(request.target, "r+") as handle:
        entry = handle["entry"]
        result = entry["rsm"]
        if tamper == "kind-opaque":
            del entry.attrs[ANALYSIS_KIND_ATTR]
            entry.attrs.create(
                ANALYSIS_KIND_ATTR,
                np.bytes_(b"rsm"),
                dtype=h5py.opaque_dtype(np.dtype("S3")),
            )
        elif tamper == "axes-opaque":
            del result.attrs["axes"]
            result.attrs.create(
                "axes",
                np.asarray([b"h", b"k", b"l"], dtype="S1"),
                dtype=h5py.opaque_dtype(np.dtype("S1")),
            )
        elif tamper == "provenance-opaque":
            raw = request.provenance_json.encode("utf-8")
            del entry["provenance_json"]
            entry.create_dataset(
                "provenance_json",
                data=np.bytes_(raw),
                dtype=h5py.opaque_dtype(np.dtype(f"S{len(raw)}")),
            )
        else:
            enum = h5py.enum_dtype({"ONE": 1}, basetype="u1")
            del entry.attrs["ssrl_schema_version"]
            entry.attrs.create(
                "ssrl_schema_version",
                np.uint8(1),
                dtype=enum,
            )
    with pytest.raises(AnalysisArtifactInvalid):
        inspect_analysis_artifact(request.target)


@pytest.mark.parametrize("location", ("entry", "result"))
def test_detached_admission_rejects_vlen_provenance_before_payload_read(
    tmp_path,
    location,
):
    request = _request(
        tmp_path / "vlen-provenance.nexus",
        AnalysisArtifactKind.RSM,
    )
    receipt = admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    with pytest.raises(TypeError):
        AnalysisArtifactReceipt(
            receipt.request,
            receipt.terminal,
            receipt.inspection,
        )
    with h5py.File(request.target, "r+") as handle:
        parent = (
            handle["entry"]
            if location == "entry"
            else handle["entry/rsm"]
        )
        del parent["provenance_json"]
        parent.create_dataset(
            "provenance_json",
            data=request.provenance_json,
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
    with pytest.raises(AnalysisArtifactInvalid, match="fixed-width storage"):
        inspect_analysis_artifact(request.target)


def test_detached_admission_rejects_oversized_fixed_provenance(tmp_path):
    request = _request(
        tmp_path / "oversized-provenance.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    oversized = b"x" * ((1 << 20) + 1)
    with h5py.File(request.target, "r+") as handle:
        entry = handle["entry"]
        del entry["provenance_json"]
        entry.create_dataset("provenance_json", data=np.bytes_(oversized))
    with pytest.raises(AnalysisArtifactInvalid, match="provenance is oversized"):
        inspect_analysis_artifact(request.target)


def test_detached_admission_normalizes_deep_json_to_schema_refusal(tmp_path):
    request = _request(
        tmp_path / "deep-provenance.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    nested = '{"nested":' + ("[" * 65) + "0" + ("]" * 65) + "}"
    with h5py.File(request.target, "r+") as handle:
        entry = handle["entry"]
        del entry["provenance_json"]
        entry.create_dataset(
            "provenance_json",
            data=np.bytes_(nested.encode("utf-8")),
        )
    with pytest.raises(AnalysisArtifactInvalid, match="nesting"):
        inspect_analysis_artifact(request.target)


def test_detached_admission_rejects_oversized_compressed_chunk(tmp_path):
    request = _request(
        tmp_path / "oversized-chunk.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    axis_size = 1_000_000
    with h5py.File(request.target, "r+") as handle:
        result = handle["entry/rsm"]
        del result["l"]
        result.create_dataset(
            "l",
            data=np.linspace(0.0, 1.0, axis_size, dtype=np.float32),
        )
        del result["intensity"]
        result.create_dataset(
            "intensity",
            shape=(3, 4, axis_size),
            chunks=(3, 4, axis_size),
            dtype=np.float32,
            fillvalue=0.0,
            compression="gzip",
        )
    with pytest.raises(AnalysisArtifactInvalid, match="chunks exceed"):
        inspect_analysis_artifact(request.target)


def test_detached_admission_rejects_oversized_axis_chunk(tmp_path):
    request = _request(
        tmp_path / "oversized-axis-chunk.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    with h5py.File(request.target, "r+") as handle:
        result = handle["entry/rsm"]
        del result["h"]
        result.create_dataset(
            "h",
            shape=(3,),
            maxshape=(None,),
            chunks=(3_000_000,),
            dtype=np.float32,
            fillvalue=0.0,
        )
    with pytest.raises(AnalysisArtifactInvalid, match="chunks exceed"):
        inspect_analysis_artifact(request.target)


@pytest.mark.parametrize(
    "indirection",
    ("soft", "alias", "vds", "external", "external-link"),
)
def test_detached_admission_rejects_indirect_and_aliased_payloads(
    tmp_path,
    indirection,
):
    request = _request(
        tmp_path / f"indirect-{indirection}.nexus",
        AnalysisArtifactKind.RSM,
    )
    admit_analysis_artifact(
        request,
        coordinator=OutputTransactionCoordinator(),
    ).publish(_writer(request))
    with h5py.File(request.target, "r+") as handle:
        result = handle["entry/rsm"]
        if indirection == "soft":
            del result["h"]
            result["h"] = h5py.SoftLink("/entry/rsm/intensity")
        elif indirection == "alias":
            del result["provenance_json"]
            result["provenance_json"] = handle["entry/provenance_json"]
        elif indirection == "vds":
            source = tmp_path / "vds-source.h5"
            with h5py.File(source, "w") as source_handle:
                source_handle.create_dataset(
                    "values",
                    data=np.arange(7, dtype=np.float32),
                )
            del result["intensity"]
            layout = h5py.VirtualLayout(shape=(7,), dtype=np.float32)
            layout[:] = h5py.VirtualSource(str(source), "values", shape=(7,))
            result.create_virtual_dataset("intensity", layout)
        elif indirection == "external":
            external = tmp_path / "external.bin"
            external.write_bytes(np.arange(7, dtype=np.float32).tobytes())
            del result["intensity"]
            result.create_dataset(
                "intensity",
                shape=(7,),
                dtype=np.float32,
                external=[(str(external), 0, 7 * 4)],
            )
        else:
            external = tmp_path / "external-link.h5"
            with h5py.File(external, "w") as external_handle:
                external_handle.create_dataset(
                    "h",
                    data=np.linspace(-1.0, 1.0, 3, dtype=np.float32),
                )
            del result["h"]
            result["h"] = h5py.ExternalLink(str(external), "/h")
    match = "hard-link alias" if indirection == "alias" else None
    with pytest.raises(AnalysisArtifactInvalid, match=match):
        inspect_analysis_artifact(request.target)


# ---------------------------------------------------------------------------
# The Windows stat shape (PR #1 2026-09-11): pathname ctime = creation time,
# descriptor ctime = change time.  Inspection fences the opened HDF5
# descriptor against the pathname admission stat; the seam is the only
# reason the two agree on win32.
# ---------------------------------------------------------------------------


def _published_stitch_1d(tmp_path) -> AnalysisArtifactRequest:
    request = _request(tmp_path / "stitch_1d.nexus", AnalysisArtifactKind.STITCH_1D)
    admit_analysis_artifact(
        request, coordinator=OutputTransactionCoordinator()
    ).publish(_writer(request))
    return request


def test_win32_pathname_ctime_shape_is_refused_while_ctime_is_identity(
    tmp_path, monkeypatch, ctime_seam, win32_pathname_ctime,
):
    request = _published_stitch_1d(tmp_path)
    monkeypatch.setattr(ctime_seam, "IDENTITY_CARRIES_CTIME", True)
    win32_pathname_ctime(request.target)
    with pytest.raises(
        AnalysisArtifactInvalid, match="changed while opening detached admission",
    ):
        inspect_analysis_artifact(request.target)


def test_win32_identity_inspects_and_reads_the_pathname_ctime_shape(
    tmp_path, monkeypatch, ctime_seam, win32_pathname_ctime,
):
    request = _published_stitch_1d(tmp_path)
    with open(request.target, "rb") as handle:
        descriptor_ctime_ns = os.fstat(handle.fileno()).st_ctime_ns
    monkeypatch.setattr(ctime_seam, "IDENTITY_CARRIES_CTIME", False)
    gap_ns = win32_pathname_ctime(request.target)
    assert os.stat(request.target).st_ctime_ns == descriptor_ctime_ns - gap_ns

    inspection = inspect_analysis_artifact(request.target, expected_request=request)

    assert inspection.kind is AnalysisArtifactKind.STITCH_1D
    assert inspection.storage_revision[4] == 0
    payload = read_analysis_artifact(request.target)
    assert payload.inspection == inspection


def older_stitch_file(target: Path, kind: AnalysisArtifactKind) -> Path:
    """A file whose older-layout envelope says Stitch (RSM's envelope relabelled: its result graph is not a
    Stitch one, and nothing checks it)."""
    request = _request(target, AnalysisArtifactKind.RSM)
    admit_analysis_artifact(request, coordinator=OutputTransactionCoordinator()).publish(_writer(request))
    with h5py.File(target, "r+") as handle:
        entry = handle["entry"]
        del entry.attrs[ANALYSIS_KIND_ATTR]
        entry.attrs.create(ANALYSIS_KIND_ATTR, np.bytes_(kind.value.encode()))
    return target


@pytest.mark.parametrize("kind", (AnalysisArtifactKind.STITCH_1D, AnalysisArtifactKind.STITCH_2D))
def test_an_older_stitch_artifact_is_refused(tmp_path, kind):
    """A Stitch result is an Int record (maintainer, 2026-09-29: no compatibility with earlier Stitch outputs;
    2026-09-30: "Remove old format"); a file in the older artifact layout that says Stitch is not read."""
    target = older_stitch_file(tmp_path / f"older-{kind.value}.nexus", kind)
    with pytest.raises(AnalysisArtifactInvalid, match="Int record"):
        inspect_analysis_artifact(target)


@pytest.mark.parametrize("kind", (AnalysisArtifactKind.STITCH_1D, AnalysisArtifactKind.STITCH_2D))
def test_replace_admits_an_older_stitch_file_of_its_kind(tmp_path, kind):
    """The refusal says "stitch it again", and Replace may: it admits an older Stitch file of its kind as
    the target it overwrites (after the old layout's removal it refused its own remedy; a Stitch 1D's since
    the records). An older file of the other Stitch kind is still not replaced. The whole run onto one:
    ``tests/xdart/tools/test_stitch_native_values.py``."""
    target = older_stitch_file(tmp_path / "older.nexus", kind)

    def native(request_kind):
        return AnalysisArtifactRequest(
            target, request_kind, AnalysisArtifactOverwrite.REPLACE, _digest("request"), _digest("source"),
            _digest("plan"), _digest("provenance"), {"kind": request_kind.value},
            schema_version=ANALYSIS_SCHEMA_VERSION_STITCH_NATIVE)
    other = (AnalysisArtifactKind.STITCH_2D if kind is AnalysisArtifactKind.STITCH_1D
             else AnalysisArtifactKind.STITCH_1D)
    with pytest.raises(AnalysisArtifactInvalid, match="Int record"):
        admit_analysis_artifact(native(other), coordinator=OutputTransactionCoordinator())
    admit_analysis_artifact(native(kind), coordinator=OutputTransactionCoordinator()).abort()
    with pytest.raises(AnalysisArtifactInvalid, match="Int record"):  # untouched
        inspect_analysis_artifact(target)


def test_a_stitch_2d_request_is_a_native_records():
    """The old Stitch 2D layout was removed (2026-09-30): a Stitch 2D artifact is a native record (version 6
    or 7), never the older layout's request."""
    with pytest.raises(ValueError, match="native record"):
        _request(Path("/tmp/older-stitch-2d.nexus"), AnalysisArtifactKind.STITCH_2D)


@pytest.mark.parametrize("kind", (AnalysisArtifactKind.RSM, AnalysisArtifactKind.STITCH_1D))
def test_a_result_is_read_through_another_spelling_of_its_folder_and_a_renamed_copy_is_not(tmp_path, kind):
    """Beamline, 2026-12-01 (Windows: a mapped drive, X:/bl17-2/..., is the share's \\\\server path once resolved). A
    run records its resolved target, and reading the result at the X: spelling refused it as "records a private
    candidate path". A symlinked folder spells one folder two ways here: a result written through the real folder is
    read through the alias, by its header and in full. A copy under another name still records the original's name
    and is still refused."""
    from xrd_tools.io.analysis_artifact import admit_analysis_artifact, inspect_analysis_artifact_header
    real = tmp_path / "real"
    real.mkdir()
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("this platform makes no folder symlink here")
    target = real / "scan_7.nexus"
    request = _request(target, kind)
    admit_analysis_artifact(request).publish(_writer(request))
    assert inspect_analysis_artifact_header(alias / "scan_7.nexus", expected_kind=kind).kind is kind
    assert read_analysis_artifact(alias / "scan_7.nexus", expected_kind=kind) is not None
    copy = real / "scan_8.nexus"
    shutil.copyfile(target, copy)
    for path in (copy, alias / "scan_8.nexus"):
        with pytest.raises(AnalysisArtifactInvalid, match="private candidate path"):
            inspect_analysis_artifact_header(path, expected_kind=kind)
