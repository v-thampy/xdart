from __future__ import annotations
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, fields, replace
from enum import Enum
import hashlib, json, math, os
from pathlib import Path
import re, threading
import tempfile
from types import MappingProxyType, SimpleNamespace
from typing import Any
import numpy as np
from xrd_tools.core.invalid import detector_value_mask
from xrd_tools.core.provenance import read_provenance
from xrd_tools.core.scan import Scan, ScanFrame, SourceKind, SourceSpec
from xrd_tools.core.strictness import GIAllDummyError, MissingNormalizationError, StrictPolicy
from xrd_tools.io.append import AppendIntent, science_fingerprint
from xrd_tools.io.image import load_mask, read_detector_image_layout
from xrd_tools.io.nexus_record import _average_count_chunks, _average_count_digest
from xrd_tools.io.output_transaction import (
    StreamTerminal, TargetSnapshot, _normalize_target, capture_target_snapshot,
)
from xrd_tools.io.finite_artifact import _FinitePublicationSession
from xrd_tools.io.nexus import open_nexus_writer
from xrd_tools.io.output_safety import paths_same_file
from xrd_tools.io.output_path import (
    OVERWRITE_MODE,
    artifact_family_from_source,
    resolve_finite_output_target,
    resolve_output_target,
)
from xrd_tools.io.read import _read_average_lineage, get_average_finite_counts, resolve_source_master
from xrd_tools.io.record_writer import WriterIncomplete
from xrd_tools.io.schema import PROCESSED_SCHEMA_VERSION
from xrd_tools.reduction.background import FrameBackgroundPlan, resolve_frame_background
from xrd_tools.reduction.core import GIMode, Integration1DPlan, Integration2DPlan, NexusSink, ReductionPlan, _with_variance, run_reduction
from xrd_tools.session.experiment_state import CalibrationState, DetectorImageState, FactStatus, MaskState, PoniValues
from xrd_tools.session import policy as _resource_policy
from xrd_tools.session.policy import SessionResourceAllocation, requirements_from, resolve_session_policy
from xrd_tools.session.run_configuration import FrozenSourceSpec
from xrd_tools.session.scan_session import required_result_modes
from xrd_tools.sources.execution_graph import PreparedSourceExecutionGraph, SourceCleanupFailed, SourceCleanupPending, SourceRevisionChanged, append_source_from_execution_graph, graph_saturation, open_source_execution_graph, qualify_source_execution_graph, requalify_source_execution_graph, source_execution_projection, source_graph_digest, source_snapshots_projection, stable_lineage_projection, validate_source_state_sweep
from xrd_tools.sources.selection import image_series_spec, is_single_image_spec, single_image_spec
_COUNT_POLICY = 'average_scan_v1'
_COUNT_DTYPE = np.dtype('<u4')
_COUNT_DIGEST = re.compile('[0-9a-f]{64}\\Z')
_MAX_CONTRIBUTORS = 1000000
_READER_BINDING = 'average_closed_v1'
_JSON_MAX_BYTES, _JSON_MAX_DEPTH, _JSON_MAX_NODES = 1 << 16, 8, 4096
_METADATA_MAX_KEYS = 64
_STATIC_MASK_COPY_CHUNK_BYTES = 1 << 16
_STATIC_MASK_COMPATIBILITY_FLOOR_BYTES = 64 << 20
_STATIC_MASK_HEADER_ALLOWANCE_BYTES = 1 << 20
_STAGES = frozenset({'qualify', 'read', 'average', 'reduce', 'write', 'settle'})
def _reject(condition: bool, message: str, error=ValueError) -> None:
    if condition:
        raise error(message)
def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()
def _freeze_json(value: Any, count: list[int], active: set[int], depth: int=0):
    count[0] += 1
    _reject(count[0] > _JSON_MAX_NODES, 'Average JSON extras exceed the occurrence limit')
    if value is None or type(value) in {bool, int, str}:
        return ('scalar', value)
    if type(value) is float:
        _reject(not math.isfinite(value), 'Average JSON extras contain a nonfinite float')
        return ('scalar', value)
    _reject(not isinstance(value, Mapping) and type(value) not in {list, tuple}, 'Average JSON extras contain a non-JSON value', TypeError)
    _reject(depth >= _JSON_MAX_DEPTH, 'Average JSON extras exceed the nesting limit')
    identity = id(value)
    _reject(identity in active, 'Average JSON extras contain a cycle')
    active.add(identity)
    try:
        if isinstance(value, Mapping):
            rows = []
            for key, item in value.items():
                _reject(type(key) is not str or not key, 'Average JSON object keys must be nonempty strings', TypeError)
                rows.append((key, _freeze_json(item, count, active, depth + 1)))
            return ('object', tuple(sorted(rows)))
        return ('array', tuple((_freeze_json(item, count, active, depth + 1) for item in value)))
    finally:
        active.remove(identity)
def _thaw_json(value: tuple) -> Any:
    tag, body = value
    if tag == 'scalar':
        return body
    if tag == 'array':
        return tuple((_thaw_json(item) for item in body))
    if tag == 'object':
        return {key: _thaw_json(item) for key, item in body}
    raise ValueError('Average frozen JSON tag is invalid')
def _semantic_pairs(value: tuple[tuple[str, tuple], ...]) -> dict[str, Any]:
    return {key: _thaw_json(item) for key, item in value}
def _freeze_pairs(value: Mapping[str, Any], count: list[int]) -> tuple:
    _reject(not isinstance(value, Mapping), 'Average extras must be a mapping', TypeError)
    rows = []
    for key, item in value.items():
        _reject(type(key) is not str or not key, 'Average extra keys must be nonempty strings', TypeError)
        rows.append((key, _freeze_json(item, count, set())))
    return tuple(sorted(rows))
def _copy_calibration(value: CalibrationState) -> CalibrationState:
    _reject(type(value) is not CalibrationState, 'Average calibration must be an exact CalibrationState', TypeError); poni = value.values
    copied_values = None if poni is None else PoniValues(*(getattr(poni, item.name) for item in fields(PoniValues)))
    mask = value.mask; copied_mask = MaskState(mask.source_uri, mask.sha256, mask.dtype, tuple(mask.shape), mask.status)
    flat, dark = (DetectorImageState(item.source_uri, item.sha256, tuple(item.shape), item.status, item.min_fraction) for item in (value.flat, value.dark))
    return CalibrationState(copied_values, value.detector_id, dict(value.detector_config), value.value_fingerprint, value.source_sha256, value.source_uri, copied_mask, value.status, value.parallax, flat, dark)
def _copy_background(value: FrameBackgroundPlan | None) -> FrameBackgroundPlan | None:
    if value is None: return None
    _reject(type(value) is not FrameBackgroundPlan, 'Average background must be an exact FrameBackgroundPlan', TypeError)
    if value.mode == 'None': return None
    return FrameBackgroundPlan(**{item.name: getattr(value, item.name) for item in fields(FrameBackgroundPlan)})
def _absolute(value: str | Path, *, optional: bool=False) -> str | None:
    if optional and (value is None or str(value) == ''): return None
    _reject(not isinstance(value, (str, Path)) or not str(value), 'Average path is empty or invalid'); return os.path.abspath(os.path.expanduser(str(value)))
def _average_target(value: str | Path) -> str:
    """Normalize every generated Average artifact through the shared owner."""
    requested = Path(_absolute(value))
    return str(resolve_output_target(
        requested.parent,
        requested.stem,
        mode=OVERWRITE_MODE,
        explicit_target=requested,
    ))
def _metadata_keys(value, name: str, *, optional: bool) -> tuple[str, ...] | None:
    if optional and value is None: return None
    _reject(type(value) is not tuple, f'{name} must be an exact tuple', TypeError)
    _reject(any((type(item) is not str or not item for item in value)), f'{name} must contain nonempty exact strings')
    _reject(len(value) != len(set(value)), f'{name} contains a duplicate metadata key')
    _reject(len(value) > _METADATA_MAX_KEYS, f'{name} exceeds the metadata-key cap')
    return tuple(value)
def _compact_source(value: SourceSpec) -> FrozenSourceSpec:
    _reject(type(value) is not SourceSpec, 'Average source must be an exact SourceSpec', TypeError)
    kind = SourceKind(getattr(value.kind, 'value', value.kind))
    if kind is not SourceKind.TIFF_SERIES:
        return FrozenSourceSpec.from_source(value)
    options = dict(value.options)
    allowed = {'selected_file', 'files', 'pattern', 'scan_name', 'metadata_format', 'selection_mode', 'meta_dir', 'detector_shape', 'detector', 'raw_dtype', 'raw_header_skip', 'admitted_motor_values', 'point_images'}
    _reject(set(options) - allowed, 'Average TIFF source has unsupported options')
    selected = options.get('selected_file')
    _reject(type(selected) is not str or not selected, 'Average TIFF source has no selected member')
    expanded = single_image_spec(selected, metadata_format=options.get('metadata_format')) if is_single_image_spec(value) else image_series_spec(selected, metadata_format=options.get('metadata_format'))
    members = tuple((str(item) for item in expanded.options.get('files', ())))
    _reject(not members or sum((item == selected for item in members)) != 1, 'Average TIFF selection is empty or ambiguous')
    frozen_options = {key: item for key, item in dict(expanded.options).items() if key not in {'files', 'admitted_motor_values'}}
    for key in ('meta_dir', 'detector_shape', 'detector', 'raw_dtype', 'raw_header_skip', 'point_images'):
        if key in options:
            frozen_options[key] = options[key]
    frozen_options['average_compact_series_v1'] = True
    return FrozenSourceSpec.from_source(SourceSpec(expanded.uri, expanded.kind, metadata_uri=value.metadata_uri, entry=value.entry, options=frozen_options))
def _integration_1d(value: Integration1DPlan | None, count: list[int]):
    if value is None:
        return None
    _reject(type(value) is not Integration1DPlan, 'Average 1-D plan must be exact', TypeError)
    return (value.npt, value.unit, value.method, value.radial_range, value.azimuth_range, value.monitor_key, value.error_model, value.polarization_factor, value.npt_rad, value.azimuth_offset, _freeze_pairs(value.extra, count))
def _integration_2d(value: Integration2DPlan | None, count: list[int]):
    if value is None:
        return None
    _reject(type(value) is not Integration2DPlan, 'Average 2-D plan must be exact', TypeError)
    return (value.npt_rad, value.npt_azim, value.unit, value.method, value.radial_range, value.azimuth_range, value.azimuth_offset, value.monitor_key, value.error_model, value.polarization_factor, _freeze_pairs(value.extra, count))
def _gi(value: GIMode | None):
    if value is None:
        return None
    _reject(type(value) is not GIMode, 'Average GI plan must be exact', TypeError)
    return (value.incident_angle, value.incidence_motor, value.tilt_angle, value.sample_orientation, value.method, value.mode_1d.value, value.mode_2d.value, value.npt_oop, value.gi_exit_angle_convention)


def _gi_convention(value: tuple) -> str:
    from xrd_tools.corrections.grazing import (
        LEGACY_GI_EXIT_ANGLE_CONVENTION,
        validate_gi_exit_angle_convention,
    )
    _reject(type(value) is not tuple or len(value) not in {8, 9}, 'Average GI recipe has an unsupported keyset')
    return (LEGACY_GI_EXIT_ANGLE_CONVENTION if len(value) == 8
            else validate_gi_exit_angle_convention(value[8]))
@dataclass(frozen=True, slots=True, init=False)
class AverageScanRecipe:
    api_version: str; source: FrozenSourceSpec
    target: str; entry: str; source_base: str | None
    output_mode: str; live_mode: bool
    save_xye: bool; batch_mode: bool
    integration_1d: tuple | None; integration_2d: tuple | None
    integrator_gi: tuple | None
    threshold_min: float | None; threshold_max: float | None
    mask_saturation: bool; reduction_extra: tuple[tuple[str, tuple], ...]
    calibration: CalibrationState; background: FrameBackgroundPlan | None
    numeric_metadata_keys: tuple[str, ...] | None; invariant_metadata_keys: tuple[str, ...]
    envelope_bytes: int | None; resource_requests: tuple[tuple[str, int], ...]
    resource_env: tuple[tuple[str, str], ...]
    #: GI-CORRECTIONS-1222 (I7): the effective GI correction spec as authored (frozen JSON), or None; bound once at the
    #: Average's one effective energy before reduction (``_bound_reduction``)
    gi_corrections: tuple | None
    def __init__(self, source, target, reduction=None, *, entry='entry', source_base=None, output_mode='Overwrite', live_mode=False, save_xye=False, batch_mode=False, calibration=CalibrationState(), background=None, numeric_metadata_keys=None, invariant_metadata_keys=(), envelope_bytes=None, resource_requests=None, resource_env=None, **canonical) -> None:
        if type(source) is FrozenSourceSpec and reduction is None:
            required = {'api_version', 'integration_1d', 'integration_2d', 'integrator_gi', 'threshold_min', 'threshold_max', 'mask_saturation', 'reduction_extra', 'gi_corrections'}
            _reject(set(canonical) != required or canonical['api_version'] != _COUNT_POLICY, 'Average canonical recipe reconstruction is invalid', TypeError)
            values = {'api_version': _COUNT_POLICY, 'source': source, 'target': _average_target(target), 'entry': entry, 'source_base': source_base, 'output_mode': output_mode, 'live_mode': live_mode, 'save_xye': save_xye, 'batch_mode': batch_mode, **{key: canonical[key] for key in required - {'api_version'}}, 'calibration': _copy_calibration(calibration), 'background': _copy_background(background), 'numeric_metadata_keys': numeric_metadata_keys, 'invariant_metadata_keys': invariant_metadata_keys, 'envelope_bytes': envelope_bytes, 'resource_requests': tuple(resource_requests), 'resource_env': tuple(resource_env)}
            for name, item in values.items():
                object.__setattr__(self, name, item)
            return
        _reject(canonical or type(reduction) is not ReductionPlan or reduction.mask is not None or reduction.flat is not None or reduction.dark is not None, 'Average recipe requires one exact mask-, flat- and dark-free ReductionPlan', TypeError)
        _reject(type(entry) is not str or not entry or '/' in entry or (entry in {'.', '..'}), 'Average entry must be one nonempty component')
        mode = str(output_mode).strip().casefold()
        _reject(mode not in {'append', 'overwrite'}, 'Average output mode is invalid')
        _reject(any((type(value) is not bool for value in (live_mode, save_xye, batch_mode, reduction.mask_saturation))), 'Average Boolean fields must be exact', TypeError)
        numeric = _metadata_keys(numeric_metadata_keys, 'numeric_metadata_keys', optional=True)
        invariant = _metadata_keys(invariant_metadata_keys, 'invariant_metadata_keys', optional=False)
        _reject(numeric is not None and set(numeric) & set(invariant), 'Average metadata key roles overlap')
        _reject(envelope_bytes is not None and (type(envelope_bytes) is not int or envelope_bytes <= 0), 'Average envelope_bytes must be a positive exact integer')
        requests = resource_requests or {}
        env = resource_env or {}
        _reject(not isinstance(requests, Mapping) or 'owner_block_bytes' in requests, 'Average owns the owner_block_bytes request')
        _reject(any((type(key) is not str or type(item) is not int or type(item) is bool for key, item in requests.items())), 'Average resource requests are invalid', TypeError)
        _reject(not isinstance(env, Mapping) or len(env) > 32 or any((type(key) is not str or type(item) is not str for key, item in env.items())) or (sum((len(key.encode()) + len(item.encode()) for key, item in env.items())) > 8192), 'Average resource environment is invalid')
        count = [0]
        one = _integration_1d(reduction.integration_1d, count)
        two = _integration_2d(reduction.integration_2d, count)
        extra = _freeze_pairs(reduction.extra, count)
        values = {'api_version': _COUNT_POLICY, 'source': _compact_source(source), 'target': _average_target(target), 'entry': entry, 'source_base': _absolute(source_base, optional=True), 'output_mode': mode.title(), 'live_mode': live_mode, 'save_xye': save_xye, 'batch_mode': batch_mode, 'integration_1d': one, 'integration_2d': two, 'integrator_gi': _gi(reduction.gi), 'threshold_min': reduction.threshold_min, 'threshold_max': reduction.threshold_max, 'mask_saturation': reduction.mask_saturation, 'reduction_extra': extra, 'gi_corrections': None if reduction.gi_corrections is None else _freeze_pairs(reduction.gi_corrections.to_dict(), count), 'calibration': _copy_calibration(calibration), 'background': _copy_background(background), 'numeric_metadata_keys': numeric, 'invariant_metadata_keys': invariant, 'envelope_bytes': envelope_bytes, 'resource_requests': tuple(sorted(requests.items())), 'resource_env': tuple(sorted(env.items()))}
        _reject(len(_canonical(_recipe_payload_values(values))) > _JSON_MAX_BYTES, 'Average recipe JSON projection exceeds 64 KiB')
        for name, item in values.items():
            object.__setattr__(self, name, item)
def _thaw_reduction(recipe: AverageScanRecipe) -> ReductionPlan:
    one = recipe.integration_1d
    two = recipe.integration_2d
    gi = recipe.integrator_gi
    plan = ReductionPlan(integration_1d=None if one is None else Integration1DPlan(npt=one[0], unit=one[1], method=one[2], radial_range=one[3], azimuth_range=one[4], monitor_key=one[5], error_model=one[6], polarization_factor=one[7], npt_rad=one[8], azimuth_offset=one[9], extra=_semantic_pairs(one[10])), integration_2d=None if two is None else Integration2DPlan(npt_rad=two[0], npt_azim=two[1], unit=two[2], method=two[3], radial_range=two[4], azimuth_range=two[5], azimuth_offset=two[6], monitor_key=two[7], error_model=two[8], polarization_factor=two[9], extra=_semantic_pairs(two[10])), gi=None if gi is None else GIMode(incident_angle=gi[0], incidence_motor=gi[1], tilt_angle=gi[2], sample_orientation=gi[3], method=gi[4], mode_1d=gi[5], mode_2d=gi[6], npt_oop=gi[7], gi_exit_angle_convention=_gi_convention(gi)), mask=None, threshold_min=recipe.threshold_min, threshold_max=recipe.threshold_max, mask_saturation=recipe.mask_saturation, extra=_semantic_pairs(recipe.reduction_extra))
    if recipe.gi_corrections is not None:
        from xrd_tools.corrections.grazing import GICorrections
        plan = replace(plan, gi_corrections=GICorrections.from_dict(_semantic_pairs(recipe.gi_corrections)))
    return plan
def _calibration_payload(value: CalibrationState) -> dict[str, Any]:
    poni = value.values
    payload = {'values': None if poni is None else {item.name: getattr(poni, item.name) for item in fields(PoniValues)}, 'detector_id': value.detector_id, 'detector_config': _plain_json(value.detector_config), 'value_fingerprint': value.value_fingerprint, 'source_sha256': value.source_sha256, 'source_uri': value.source_uri, 'mask': {item.name: getattr(value.mask, item.name).value if item.name == 'status' else getattr(value.mask, item.name) for item in fields(MaskState)}, 'status': value.status.value}
    if value.parallax is not None: payload['parallax'] = value.parallax
    for name in ('flat', 'dark'):
        image = getattr(value, name)
        if image.status is not FactStatus.ABSENT:
            payload[name] = {'source_uri': image.source_uri, 'sha256': image.sha256,
                             'shape': list(image.shape), 'status': image.status.value,
                             **({} if image.min_fraction is None else {'min_fraction': image.min_fraction})}
    return payload
def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json(item) for key, item in value.items()}
    if type(value) in {tuple, list}:
        return [_plain_json(item) for item in value]
    return value
def _recipe_payload_values(values: Mapping[str, Any]) -> dict[str, Any]:
    semantic = lambda value: None if value is None else [*value[:-1], _semantic_pairs(value[-1])]
    background = values['background']
    payload = {'api_version': values['api_version'], 'source': values['source'].as_dict(), 'target': values['target'], 'entry': values['entry'], 'source_base': values['source_base'], 'output_mode': values['output_mode'], 'live_mode': values['live_mode'], 'save_xye': values['save_xye'], 'batch_mode': values['batch_mode'], 'integration_1d': semantic(values['integration_1d']), 'integration_2d': semantic(values['integration_2d']), 'integrator_gi': values['integrator_gi'], 'threshold_min': values['threshold_min'], 'threshold_max': values['threshold_max'], 'mask_saturation': values['mask_saturation'], 'reduction_extra': _semantic_pairs(values['reduction_extra']), 'calibration': _calibration_payload(values['calibration']), 'background': None if background is None else background.to_mapping(), 'numeric_metadata_keys': values['numeric_metadata_keys'], 'invariant_metadata_keys': values['invariant_metadata_keys'], 'envelope_bytes': values['envelope_bytes'], 'resource_requests': values['resource_requests'], 'resource_env': values['resource_env']}
    if values.get('gi_corrections') is not None:
        payload['gi_corrections'] = _semantic_pairs(values['gi_corrections'])
    return payload
def _recipe_payload(recipe: AverageScanRecipe) -> dict[str, Any]:
    return _recipe_payload_values({item.name: getattr(recipe, item.name) for item in fields(recipe)})
@dataclass(frozen=True, slots=True)
class AverageScanPlan:
    recipe: AverageScanRecipe; source_graph_digest: str; contributor_extent: int
    detector_shape: tuple[int, int]; native_dtype: str; output_artifact: str
    version_identity: str; expected_target_snapshot: TargetSnapshot
    numeric_metadata_keys: tuple[str, ...]; invariant_metadata_keys: tuple[str, ...]; allocation: SessionResourceAllocation
    direct_eiger_eligible: bool; science_identity: str; operation_identity: str
    logical_labels: tuple[int, ...] = (1,)
    #: The source's resolved automatic ceiling when it is not the data type's maximum (decision 39):
    #: each contributor also leaves out native values at or above it. In the science identity only when set.
    saturation: int | None = None
    def __post_init__(self) -> None:
        _reject(type(self.recipe) is not AverageScanRecipe or type(self.contributor_extent) is not int or (not 1 <= self.contributor_extent <= _MAX_CONTRIBUTORS) or (type(self.detector_shape) is not tuple) or (len(self.detector_shape) != 2) or any((type(item) is not int or item <= 0 for item in self.detector_shape)) or (type(self.output_artifact) is not str or not os.path.isabs(self.output_artifact)) or _COUNT_DIGEST.fullmatch(self.version_identity) is None or (type(self.expected_target_snapshot) is not TargetSnapshot) or (type(self.allocation) is not SessionResourceAllocation) or type(self.direct_eiger_eligible) is not bool or (self.logical_labels != (1,)), 'Average scan plan is invalid')
@dataclass(frozen=True, slots=True)
class AverageScanProgress:
    operation_identity: str; stage: str; completed: int; total: int; revision: int
    def __post_init__(self) -> None:
        _reject(type(self.operation_identity) is not str or self.stage not in _STAGES or any((type(item) is not int for item in (self.completed, self.total, self.revision))) or (not 0 <= self.completed <= self.total) or (self.revision < 0), 'Average progress value is invalid')


class AverageCommand(str, Enum):
    RETRY = 'retry'
    CANCEL = 'cancel'
    CLOSE = 'close'


class AveragePendingPhase(str, Enum):
    PREPARATION_CLEANUP = 'preparation-cleanup'
    SOURCE_CLEANUP = 'source-cleanup'
    OUTPUT_SETTLEMENT = 'output-settlement'


class AverageRunnerPhase(str, Enum):
    NEW = 'new'
    PREPARING = 'preparing'
    EXECUTING = 'executing'
    SOURCE_CLEANUP_PENDING = 'source-cleanup-pending'
    OUTPUT_SETTLEMENT_PENDING = 'output-settlement-pending'
    TERMINAL = 'terminal'
    CLOSED = 'closed'


@dataclass(frozen=True, slots=True)
class AverageScanPending:
    operation_identity: str
    revision: int
    phase: AveragePendingPhase
    diagnostic: str

    def __post_init__(self) -> None:
        _reject(
            type(self.operation_identity) is not str
            or type(self.revision) is not int or self.revision < 1
            or type(self.phase) is not AveragePendingPhase
            or type(self.diagnostic) is not str or not self.diagnostic,
            'Average pending token is invalid',
        )


@dataclass(frozen=True, slots=True)
class AverageScanResult:
    disposition: str; target: str; entry: str; version_identity: str
    operation_identity: str; science_identity: str
    contributor_extent: int; logical_labels: tuple[int, ...]; committed_labels: tuple[int, ...]
    metadata_denominators: tuple[tuple[str, int], ...]; finite_counts: AverageFiniteCountsEvidence | None
    diagnostic_code: str; diagnostic: str; h23_phase: str | None; commit_identity: StreamTerminal | None
    def __post_init__(self):
        # PUBLISHED_UNVERIFIED: the atomic replacement LANDED and the
        # verification after it did not.  Neither a verified commit nor a
        # clean abort -- the operator has a new file at the slot and must be
        # told so.  Codex F3 on `e06d6123`.
        terminal = self.disposition in {'COMMITTED', 'REFUSED', 'CANCELLED', 'ABORTED', 'PUBLISHED_UNVERIFIED'}
        denominators = self.metadata_denominators; logical = self.logical_labels; committed_labels = self.committed_labels
        base = all(type(value) is str for value in (self.disposition, self.target, self.entry, self.version_identity, self.operation_identity, self.science_identity, self.diagnostic_code, self.diagnostic)) and (not self.version_identity or _COUNT_DIGEST.fullmatch(self.version_identity) is not None) and type(self.contributor_extent) is int and 0 <= self.contributor_extent <= _MAX_CONTRIBUTORS and type(logical) is tuple and logical == (1,) and all(type(value) is int for value in logical) and type(denominators) is tuple and all(type(value) is tuple and len(value) == 2 and type(value[0]) is str and bool(value[0]) and type(value[1]) is int and value[1] >= 0 for value in denominators) and len({value[0] for value in denominators}) == len(denominators)
        committed = type(committed_labels) is tuple and committed_labels == (1,) and all(type(value) is int for value in committed_labels) and _COUNT_DIGEST.fullmatch(self.version_identity) is not None and type(self.finite_counts) is AverageFiniteCountsEvidence and self.finite_counts.contributor_extent == self.contributor_extent and self.h23_phase == 'committed' and type(self.commit_identity) is StreamTerminal and not self.diagnostic_code and not self.diagnostic
        empty = type(committed_labels) is tuple and committed_labels == () and self.finite_counts is None and self.commit_identity is None
        valid = committed if self.disposition == 'COMMITTED' else empty and self.h23_phase is None
        _reject(not terminal or not base or not valid, 'Average result contract is invalid')
@dataclass(frozen=True, slots=True)
class AverageContributor:
    ordinal: int; logical_index: int; source_path: str; source_frame_index: int
    dataset_path: str | None; source_start: int; source_stop: int; size: int; mtime_ns: int
    source_constituents: tuple[AverageContributor, ...] = ()
    point_images: Mapping[str, Any] | None = None
    def __post_init__(self) -> None:
        integers = (self.ordinal, self.logical_index, self.source_frame_index, self.source_start, self.source_stop, self.size, self.mtime_ns)
        _reject(any((type(item) is not int or item < 0 for item in integers)) or self.ordinal != self.logical_index or self.source_stop <= self.source_start or (type(self.source_path) is not str) or (not self.source_path) or (self.dataset_path is not None and (type(self.dataset_path) is not str or not self.dataset_path)), 'Average contributor value is invalid')
        if self.point_images is not None:
            from xrd_tools.sources.point_images import PointImagePolicy
            policy = PointImagePolicy.from_dict(self.point_images)
            _reject(type(self.source_constituents) is not tuple or len(self.source_constituents) != (1 if policy.operation == 'select' else policy.images_per_point)
                or any(type(member) is not AverageContributor or member.point_images is not None for member in self.source_constituents), 'Average point constituents are invalid')
            object.__setattr__(self, 'point_images', MappingProxyType(policy.to_dict()))
        else:
            _reject(self.source_constituents != (), 'Average native contributor has point constituents')
@dataclass(frozen=True, slots=True)
class AverageFiniteCountsEvidence:
    policy: str; contributor_extent: int; shape: tuple[int, int]; dtype: str; sha256: str
    minimum: int; maximum: int; zero_count: int; chunks: tuple[int, int]
    compression: str; compression_opts: int; shuffle: bool; fletcher32: bool
    def __post_init__(self) -> None:
        height_width = self.shape
        extent = self.contributor_extent
        _reject(self.policy != _COUNT_POLICY or type(extent) is not int or (not 1 <= extent <= _MAX_CONTRIBUTORS) or (type(height_width) is not tuple) or (len(height_width) != 2) or any((type(value) is not int or value <= 0 for value in height_width)) or (self.dtype != '<u4') or (type(self.sha256) is not str) or (_COUNT_DIGEST.fullmatch(self.sha256) is None) or any((type(value) is not int for value in (self.minimum, self.maximum, self.zero_count))) or (not 0 <= self.minimum <= self.maximum <= extent) or (not 0 <= self.zero_count < height_width[0] * height_width[1]) or (type(self.chunks) is not tuple) or (len(self.chunks) != 2) or any((type(value) is not int or value <= 0 for value in self.chunks)) or (self.chunks[1] != height_width[1]) or (self.chunks[0] > height_width[0]) or (self.compression != 'gzip') or (type(self.compression_opts) is not int) or (self.compression_opts != 1) or (self.shuffle is not True) or (self.fletcher32 is not False), 'average finite-count extent/count/zero census or schema is invalid')
@dataclass(frozen=True, slots=True)
class AverageFiniteCounts:
    evidence: AverageFiniteCountsEvidence; values: np.ndarray
    def __post_init__(self) -> None:
        _reject(type(self.evidence) is not AverageFiniteCountsEvidence, 'average finite-count evidence is invalid')
        incoming = np.asarray(self.values)
        _reject(incoming.ndim != 2 or incoming.shape != self.evidence.shape, 'average finite-count shape is invalid')
        owned = np.frombuffer(np.ascontiguousarray(incoming, dtype=_COUNT_DTYPE).tobytes(order='C'), dtype=_COUNT_DTYPE).reshape(incoming.shape)
        owned.setflags(write=False)
        _reject(int(owned.min()) != self.evidence.minimum or int(owned.max()) != self.evidence.maximum or int(np.count_nonzero(owned == 0)) != self.evidence.zero_count or (int(owned.max()) > self.evidence.contributor_extent), 'average finite-count census is invalid')
        object.__setattr__(self, 'values', owned)
    @classmethod
    def _from_owned_array(cls, evidence: AverageFiniteCountsEvidence, owner: np.ndarray) -> 'AverageFiniteCounts':
        _reject(type(evidence) is not AverageFiniteCountsEvidence or type(owner) is not np.ndarray or owner.dtype != _COUNT_DTYPE or (owner.shape != evidence.shape) or (not owner.flags.c_contiguous) or (owner.base is not None), 'average finite-count reader owner is invalid')
        owner.setflags(write=False)
        exposed = owner.view()
        exposed.setflags(write=False)
        result = object.__new__(cls)
        object.__setattr__(result, 'evidence', evidence)
        object.__setattr__(result, 'values', exposed)
        return result
def _metadata_value(row: Mapping[str, Any], key: str) -> Any:
    if key in row:
        return row[key]
    matches = [value for name, value in row.items() if type(name) is str and name.casefold() == key.casefold()]
    _reject(len(matches) > 1, 'AVERAGE_METADATA_KEY_AMBIGUOUS')
    return None if not matches else matches[0]
def _configured_key_union(*groups: tuple[str, ...]) -> tuple[str, ...]:
    domains: dict[str, str] = {}
    for group in groups:
        for key in group:
            prior = domains.setdefault(key.casefold(), key)
            _reject(prior != key, 'AVERAGE_METADATA_KEY_CASEFOLD_DOMAIN_COLLISION')
    return tuple(sorted(set(domains.values())))
def _project_metadata(row: Mapping[str, Any], numeric: tuple[str, ...], invariant: tuple[str, ...]) -> dict[str, Any]:
    return {key: _metadata_value(row, key) for key in (*numeric, *invariant)}
def _configured_roles(plan: ReductionPlan) -> tuple[str, ...]:
    monitors = tuple((item for item in (None if plan.integration_1d is None else plan.integration_1d.monitor_key, None if plan.integration_2d is None else plan.integration_2d.monitor_key) if item))
    motors = tuple((item for item in (None if plan.gi is None or plan.gi.incident_angle is not None or plan.gi.incidence_motor in {None, 'Manual'} else plan.gi.incidence_motor,) if item))
    return _configured_key_union(monitors, motors)
def _selected_metadata_keys(recipe: AverageScanRecipe, row: Mapping[str, Any], reduction: ReductionPlan) -> tuple[tuple[str, ...], tuple[str, ...]]:
    roles = _configured_roles(reduction)
    invariant = tuple(recipe.invariant_metadata_keys)
    numeric = recipe.numeric_metadata_keys
    if numeric is None:
        optional = tuple(sorted((key for key, value in row.items() if type(key) is str and type(value) in {int, float} and (type(value) is not bool) and math.isfinite(float(value)) and (key.casefold() not in {role.casefold() for role in (*roles, *invariant)}))))
        numeric = optional[:max(0, _METADATA_MAX_KEYS - len(roles))]
    numeric = _configured_key_union(tuple(numeric), roles)
    _configured_key_union(roles, tuple((key for key in (*numeric, *invariant) if key.casefold() in {role.casefold() for role in roles})))
    _reject(set(numeric) & set(invariant), 'AVERAGE_METADATA_KEY_ROLE_OVERLAP')
    _reject(len(numeric) > _METADATA_MAX_KEYS or len(invariant) > _METADATA_MAX_KEYS, 'AVERAGE_METADATA_KEY_DOMAIN_TOO_LARGE')
    return (tuple(sorted(numeric)), tuple(sorted(invariant)))
def _background_resource_terms(plan: FrameBackgroundPlan | None, pixels: int) -> tuple[int, int, int, int]:
    if plan is None or plan.mode == 'None':
        return (0, 0, 0, 0)
    _reject(type(plan) is not FrameBackgroundPlan, 'Average Background resource policy is invalid', TypeError)
    return (8 * pixels, (25 if plan.mode == 'Series Average' else 8) * pixels, 8 * pixels, 64 * 1024 ** 2)
def _conventional_owner_block_bytes(shape: tuple[int, int]) -> int:
    height, width = shape
    pixels = height * width
    frame = 8 * pixels
    counts = 4 * pixels
    mask = pixels
    rows, _ = _average_count_chunks(shape)
    evidence_scratch = 4 * (4 * rows * width)
    peak = max(2 * frame + counts + 4 * mask + _JSON_MAX_BYTES, frame + counts + mask + _JSON_MAX_BYTES + evidence_scratch)
    return (peak + frame - 1) // frame * frame


def _owner_block_bytes(
    shape: tuple[int, int], native_dtype: np.dtype, *,
    direct_eiger_eligible: bool,
) -> int:
    """Exact Average owner grant, including the optional direct decoder slot.

    The conventional peak already owns the native frame yielded to the
    accumulator.  Direct Eiger decoding needs one additional native-frame slot
    so its two-slot compressed/shuffled/output workspace can coexist with that
    yielded frame.  Non-Eiger sources retain the unchanged conventional grant.
    """
    conventional = _conventional_owner_block_bytes(shape)
    if not direct_eiger_eligible:
        return conventional
    native_frame = math.prod(shape) * int(np.dtype(native_dtype).itemsize)
    # The shared resource resolver requires owner grants in its float64
    # detector-frame quantum.  Round the one additional native slot upward;
    # the direct policy below exposes only the two native slots it can prove.
    quantum = 8 * math.prod(shape)
    required = conventional + native_frame
    return (required + quantum - 1) // quantum * quantum
def _selected_motor(recipe: AverageScanRecipe) -> str | None:
    gi = recipe.integrator_gi
    return None if gi is None or gi[1] in (None, 'Manual') else gi[1]
def _average_allocation(
    recipe: AverageScanRecipe,
    shape: tuple[int, int],
    native_dtype: np.dtype,
    *,
    direct_eiger_eligible: bool,
    allocation: SessionResourceAllocation | None = None,
) -> SessionResourceAllocation:
    descriptor = SimpleNamespace(frame_shape=shape, dtype=np.dtype('<f8'))
    terms = _background_resource_terms(recipe.background, shape[0] * shape[1])
    requirements = requirements_from(descriptor, _derived_reduction(recipe), background_bytes=terms[0], resolver_background_bytes=terms[1], worker_background_bytes=terms[2], background_binding_bytes=terms[3])
    owner = _owner_block_bytes(
        shape, native_dtype,
        direct_eiger_eligible=direct_eiger_eligible,
    )
    owner += 48 * math.prod(shape) if _point_policy(recipe) is not None else 0
    requests = dict(recipe.resource_requests); requests['owner_block_bytes'] = owner
    current = allocation if allocation is not None else resolve_session_policy(requirements, envelope_bytes=recipe.envelope_bytes, requests=requests, env=dict(recipe.resource_env)).allocation
    exact_categories = None if current is None else _resource_policy._categories(requirements, dict(current.counts))
    if current is None or current.requirements.fingerprint != requirements.fingerprint or current.owner_block_bytes != owner or dict(current.categories) != exact_categories:
        granted = None if current is None else current.owner_block_bytes
        code = 'AVERAGE_ALLOCATION_CHANGED' if allocation is not None else 'AVERAGE_OWNER_BLOCK_GRANT_INCOMPLETE'
        raise ValueError(f'{code}(required={owner}, granted={granted})')
    return current


def _direct_eiger_candidate(graph: PreparedSourceExecutionGraph) -> bool:
    return (
        graph.stamp.adapter_id == 'nexus_hdf5'
        and graph.execution_source.kind is SourceKind.EIGER_MASTER
    )


def _average_direct_chunk_policy(
    plan: AverageScanPlan, graph: PreparedSourceExecutionGraph,
):
    if not plan.direct_eiger_eligible or not _direct_eiger_candidate(graph):
        return None
    from xrd_tools.sources.eiger_direct_chunk import EigerDirectChunkPolicy

    native_frame = math.prod(plan.detector_shape) * np.dtype(plan.native_dtype).itemsize
    conventional = _conventional_owner_block_bytes(plan.detector_shape)
    # One of the direct decoder's two native slots is the conventional
    # accumulator input slot.  The Eiger allocation adds at least one more.
    _reject(
        plan.allocation.owner_block_bytes < conventional + native_frame,
        'AVERAGE_DIRECT_CHUNK_GRANT_INCOMPLETE',
    )
    return EigerDirectChunkPolicy.from_owner_grant(
        native_frame, 2 * native_frame,
    )
def _science_payload(
    recipe: AverageScanRecipe,
    numeric_metadata_keys: tuple[str, ...],
    invariant_metadata_keys: tuple[str, ...],
    saturation: int | None = None,
) -> dict[str, Any]:
    payload = _recipe_payload(recipe)
    modes = required_result_modes(_derived_reduction(recipe))
    value = {'api_version': _COUNT_POLICY, 'integration_1d': payload['integration_1d'], 'integration_2d': payload['integration_2d'], 'integrator_gi': payload['integrator_gi'], 'threshold_min': recipe.threshold_min, 'threshold_max': recipe.threshold_max, 'mask_saturation': recipe.mask_saturation, 'reduction_extra': payload['reduction_extra'], 'calibration': payload['calibration'], 'background': payload['background'], 'pixel_accumulator_policy': 'float64_ordered_inplace_v1', 'finite_count_policy': 'uint32_per_pixel_extent_1000000_v1', 'zero_count_policy': 'nan_and_all_zero_refusal_v1', 'overflow_policy': 'post_add_nonfinite_refusal_v1', 'numeric_metadata_keys': numeric_metadata_keys, 'invariant_metadata_keys': invariant_metadata_keys, 'numeric_metadata_policy': 'binary64_neumaier_per_key_denominator_v1', 'invariant_metadata_policy': 'canonical_json_scalar_exact_all_v1', 'metadata_row_policy': 'graph_bound_complete_scalar_row_256_names_65536_bytes_v1', 'metadata_source_policy': 'container_metadata_inputs_and_tiff_preparse_bounded_v2', 'configured_metadata_lookup_policy': 'exact_first_unique_casefold_single_output_domain_v2', 'default_optional_lookup_policy': 'exact_source_spelling_omit_configured_alias_v2', 'conditioning_order': ['threshold', 'frame_background', 'static_frame_mask', 'detector_value_mask', 'finite_accumulate'], 'result_modes': [f'{mode.kind}:{mode.key}' for mode in modes], 'reduction_strict_policy': {'policy': 'average_reduction_strict_v1', 'missing_normalization': True, 'gi_all_dummy': True, 'thumbnail_fallback': True}}
    if saturation is not None:  # decision 39; absent: the data type's rule, as before
        value['saturation'] = int(saturation)
    point = _point_policy(recipe)
    if point is not None:
        value['point_images'] = point.to_dict()
        value['point_variance_policy'] = 'independent_native_counts_over_point_coefficients_squared_v1'
        value['positive_total_screening'] = point.operation != 'difference'
    if 'gi_corrections' in payload:
        value['gi_corrections'] = payload['gi_corrections']
    return value
def _allocation_payload(value: SessionResourceAllocation) -> dict[str, Any]:
    return {'requirements': {item.name: getattr(value.requirements, item.name) for item in fields(value.requirements)
                             if item.name != 'gi_correction_bytes' or value.requirements.gi_correction_bytes}, 'envelope_bytes': value.envelope_bytes, 'counts': dict(value.counts), 'categories': dict(value.categories), 'minimum_bytes': value.minimum_bytes, 'floor_bytes': value.floor_bytes, 'assigned_bytes': value.assigned_bytes, 'origin': value.origin, 'oversize_excess_bytes': value.oversize_excess_bytes}
def _operation_payload(plan: AverageScanPlan) -> dict[str, Any]:
    recipe = plan.recipe
    return {'api_version': _COUNT_POLICY, 'source_graph_digest': plan.source_graph_digest, 'science_identity': plan.science_identity, 'target_anchor': recipe.target, 'output_artifact': plan.output_artifact, 'version_identity': plan.version_identity, 'entry': recipe.entry, 'source_base': recipe.source_base or '', 'output_mode': recipe.output_mode, 'live_mode': recipe.live_mode, 'save_xye': recipe.save_xye, 'batch_mode': recipe.batch_mode, 'contributor_extent': plan.contributor_extent, 'detector_shape': plan.detector_shape, 'native_dtype': plan.native_dtype, 'numeric_metadata_keys': plan.numeric_metadata_keys, 'invariant_metadata_keys': plan.invariant_metadata_keys, 'logical_labels': plan.logical_labels, 'direct_eiger_eligible': plan.direct_eiger_eligible, 'expected_target_snapshot': {item.name: getattr(plan.expected_target_snapshot, item.name) for item in fields(plan.expected_target_snapshot)}, 'resource_inputs': {'envelope_bytes': recipe.envelope_bytes, 'resource_requests': recipe.resource_requests, 'resource_env': recipe.resource_env}, 'allocation': _allocation_payload(plan.allocation)}


def _average_version_identity(
    *, source_graph_digest: str, science_identity: str, entry: str,
) -> str:
    payload = {
        'policy': 'average_create_new_v1',
        'source_graph_digest': source_graph_digest,
        'science_identity': science_identity,
        'entry': entry,
        'processed_schema_version': PROCESSED_SCHEMA_VERSION,
    }
    return hashlib.sha256(
        b'xdart.average-version.v1\x00' + _canonical(payload)
    ).hexdigest()


def _admitted_input_paths(graph, recipe=None) -> tuple[str, ...]:
    """Every file this Average has ADMITTED as input.

    The stamp's own inventory -- the master, its members, external members,
    detector dependencies and metadata sidecars -- so nothing that the operation
    reads can be mistaken for an output slot it may replace.

    PLUS THE ACTIVE MASK.  Codex R1 on `cca7d537`: the first version of this
    covered only the source graph, and the mask is not in it.  I had checked
    `CalibrationState.source_uri`, which is provenance-only, and missed
    `CalibrationState.mask.source_uri`, which `load_mask` actually READS -- so an
    Average whose slot resolved onto the operator's mask file overwrote it.
    Same data-loss class as the raw-input case, one input short.
    """
    stamp = graph.stamp
    paths = [stamp.file.path]
    paths.extend(member.path for member in stamp.members)
    paths.extend(value.file.path for value in stamp.external_members)
    paths.extend(value.path for value in stamp.dependency_files)
    paths.extend(
        value.metadata_file.path for value in stamp.metadata_sources
        if value.metadata_file is not None
    )
    calibration = getattr(recipe, 'calibration', None)
    mask = getattr(calibration, 'mask', None)
    mask_uri = getattr(mask, 'source_uri', None)
    if type(mask_uri) is str and mask_uri:
        paths.append(mask_uri)
    for name in ('flat', 'dark'):
        uri = getattr(getattr(calibration, name, None), 'source_uri', None)
        if type(uri) is str and uri:
            paths.append(uri)
    return tuple(path for path in paths if type(path) is str and path)


def _average_dimension(recipe: AverageScanRecipe) -> str:
    """The selected output dimension; a 2D result may also contain 1D."""
    return '2d' if recipe.integration_2d is not None else '1d'


def _average_output_artifact(anchor: str, *, dimension: str, artifact_family: str | None = None) -> str:
    """The stable dimension-specific Average slot beside *anchor*.

    *anchor* supplies the DIRECTORY and, absent a persisted family, the family.
    It is never written.

    The dimension comes from the frozen reduction, never a parsed filename.
    The anchor carries no run slot; a persisted family is consumed verbatim.
    """
    _reject(dimension not in {'1d', '2d'}, 'Average output dimension is invalid')
    requested = Path(anchor)
    return str(resolve_finite_output_target(
        requested.parent,
        artifact_family_from_source(requested, artifact_family),
        operation_token=f'average-{dimension}',
    ).resolve())
def _derived_reduction(recipe: AverageScanRecipe) -> ReductionPlan:
    value = _thaw_reduction(recipe)
    value.mask = None
    value.threshold_min = value.threshold_max = None
    value.mask_saturation = False
    return value
def _bound_reduction(recipe: AverageScanRecipe) -> ReductionPlan:
    """The derived plan with its GI corrections bound once at the Average's one effective energy (I7, V2-5): the
    first-valid representative of its contributors, the same value the averaged frame's mapping wavelength takes.
    Typed optics at the acquisition energy refuse without one; literal or formula optics need none."""
    value = _derived_reduction(recipe)
    if value.gi_corrections is not None:
        from xrd_tools.corrections.grazing import bind_gi_corrections_for_target
        selection = _semantic_pairs(recipe.reduction_extra).get('energy_selection')
        energy = None if not isinstance(selection, Mapping) else selection.get('energy_eV')
        value = replace(value, gi_corrections=bind_gi_corrections_for_target(value.gi_corrections, energy))
    return value
def _corrected_incidence_motor(recipe: AverageScanRecipe) -> str | None:
    """The incidence motor whose value a corrected Average's contributors must share exactly (I7), or None (no
    correction spec, or a Manual incidence that every contributor shares by construction)."""
    gi = recipe.integrator_gi
    if recipe.gi_corrections is None or gi is None or gi[0] is not None or gi[1] in {None, 'Manual'}:
        return None
    return gi[1]
def _cancelled(token: threading.Event | None) -> bool:
    _reject(token is not None and type(token) is not threading.Event, 'Average cancellation token must be an exact Event or None', TypeError)
    return bool(token is not None and token.is_set())
def _source_from_recipe(recipe: AverageScanRecipe) -> SourceSpec:
    source = recipe.source.thaw()
    _reject(type(source) is not SourceSpec, 'Average frozen source did not thaw to SourceSpec', TypeError)
    return source


def _point_policy(recipe: AverageScanRecipe):
    from xrd_tools.sources.point_images import PointImagePolicy
    value = _source_from_recipe(recipe).options.get('point_images')
    return None if value is None else PointImagePolicy.from_dict(value)
def _source_for_requalification(source: SourceSpec,
                                graph: PreparedSourceExecutionGraph) -> SourceSpec:
    if (source.kind is SourceKind.NEXUS_STACK
            and graph.execution_source.kind is SourceKind.EIGER_MASTER):
        return SourceSpec(source.uri, SourceKind.EIGER_MASTER,
            metadata_uri=source.metadata_uri, entry=source.entry,
            options=dict(source.options))
    return source
def _plan_from_prepared_graph(
    recipe: AverageScanRecipe, graph: PreparedSourceExecutionGraph,
    first_row: Mapping[str, Any], *, direct_eiger_eligible: bool,
) -> AverageScanPlan:
    extent = graph.stamp.frame_count
    point = _point_policy(recipe)
    if point is not None:
        _reject(extent % point.images_per_point != 0, 'AVERAGE_POINT_IMAGES_EXTENT_INVALID')
        extent //= point.images_per_point
    _reject(type(extent) is not int or not 1 <= extent <= _MAX_CONTRIBUTORS, 'AVERAGE_CONTRIBUTOR_EXTENT_INVALID')
    _reject(graph.detector_shape is None or graph.native_dtype is None, 'AVERAGE_DETECTOR_LAYOUT_UNAVAILABLE')
    dtype = np.dtype(graph.native_dtype)
    _reject(dtype.kind not in 'iuf' or dtype.itemsize > 8 or dtype.fields is not None, 'AVERAGE_NATIVE_DTYPE_UNSUPPORTED')
    reduction = _thaw_reduction(recipe)
    numeric, invariant = _selected_metadata_keys(recipe, first_row, reduction)
    shape = tuple((int(item) for item in graph.detector_shape))
    allocation = _average_allocation(
        recipe, shape, dtype,
        direct_eiger_eligible=direct_eiger_eligible,
    )
    graph_digest = source_graph_digest(graph)
    ceiling = graph_saturation(graph, detector=recipe.calibration.detector_id) if recipe.mask_saturation else None
    saturation = None if ceiling is None or ceiling.source == 'dtype' else ceiling.value
    science = hashlib.sha256(b'xdart.average-science.v1\x00' + _canonical(_science_payload(recipe, numeric, invariant, saturation))).hexdigest()
    version = _average_version_identity(
        source_graph_digest=graph_digest,
        science_identity=science,
        entry=recipe.entry,
    )
    output = _average_output_artifact(recipe.target, dimension=_average_dimension(recipe))
    # THE SLOT MAY NOT BE AN ADMITTED INPUT.  Codex F1 (P1) on `e06d6123`: with
    # the occupied-slot refusal gone, a raw stack sitting at the derived slot
    # name -- `scan_average.nexus` fed to an Average anchored at `scan.nexus` in
    # the same directory -- was REPLACED by the processed result.  Raw data
    # loss, no aliases and no concurrency required.  Accepted destruction of a
    # foreign OUTPUT occupant was never permission to overwrite an INPUT, and
    # this is the distinctness rule the maintainer ruled to keep.
    # Compared by file identity, so a case or symlink alias cannot slip past.
    _reject(any(paths_same_file(output, admitted)
                for admitted in _admitted_input_paths(graph, recipe)),
            'AVERAGE_OUTPUT_IS_SOURCE')
    snapshot = capture_target_snapshot(output)
    # NO `AVERAGE_OUTPUT_EXISTS` REFUSAL.  Ruled 2026-09-04: a repeat REPLACES.
    # An occupied slot used to refuse at plan time, which made "Average again
    # with a different frame selection" impossible without deleting the file by
    # hand.  `snapshot` is still captured: it is the plan-time identity of the
    # public slot, and `_target_sweep` still uses it to refuse if the slot
    # changes underneath a running Average.
    prospective = AverageScanPlan(recipe, graph_digest, extent, shape, dtype.str, output, version, snapshot, numeric, invariant, allocation, direct_eiger_eligible, science, '', saturation=saturation)
    operation = hashlib.sha256(b'xdart.average-operation.v1\x00' + _canonical(_operation_payload(prospective))).hexdigest()
    return AverageScanPlan(recipe, graph_digest, extent, shape, dtype.str, output, version, snapshot, numeric, invariant, allocation, direct_eiger_eligible, science, operation, saturation=saturation)


def _seal_published(path: str, ordinal: int) -> StreamTerminal:
    """Seal the PUBLISHED slot by observing it, never by copying a receipt.

    The candidate's own terminal cannot simply be re-pointed.  `os.replace`
    preserves device, inode, size and mtime but CHANGES ctime, and ctime is part
    of the identity `revalidate_stream_terminal` checks -- a copied receipt would
    pass here and fail later, when a Reintegrate reads this artifact as its
    predecessor.  So the digest is RECOMPUTED from the published bytes: one full
    read, which a finite operation can afford once.  Mirrors what the finite
    publisher does when it seals a file it did not itself write.  The object
    revision is the capture's descriptor view (the change time on win32, not
    a pathname stat's creation time), the origin `revalidate_stream_terminal`
    holds its descriptor views to.
    """
    observed = capture_target_snapshot(path)
    _reject(not observed.exists, 'AVERAGE_PUBLICATION_VANISHED')
    # The seal names the slot by its canonical identity, as every streamed seal does; the public
    # file keeps the caller's spelling (on Windows the two differ in case).
    return StreamTerminal(
        _normalize_target(path), int(observed.size), observed.digest, int(ordinal),
        int(observed.device), int(observed.inode),
        int(observed.mtime_ns), int(observed.ctime_ns),
    )


class _AverageCancelled(RuntimeError): pass
def _poll(token: threading.Event | None) -> None:
    if _cancelled(token):
        raise _AverageCancelled('Average operation cancelled')
def _diagnostic(value: BaseException | str) -> str:
    try:
        return str(value).encode('utf-8')[:1024].decode('utf-8', 'ignore')
    except BaseException:
        return type(value).__name__
def _result(plan: AverageScanPlan, disposition: str, *, code: str='', diagnostic: str='', denominators=(), evidence=None, h23_phase=None, commit=None) -> AverageScanResult:
    committed = (1,) if disposition == 'COMMITTED' else ()
    return AverageScanResult(disposition, plan.output_artifact, plan.recipe.entry, plan.version_identity, plan.operation_identity, plan.science_identity, plan.contributor_extent, plan.logical_labels, committed, tuple(denominators), evidence if disposition == 'COMMITTED' else None, code, diagnostic, 'committed' if disposition == 'COMMITTED' else h23_phase, commit if disposition == 'COMMITTED' else None)
def _committed_average_mismatch(result: AverageScanResult, target: str | Path, entry: str, *, dimension: str) -> str | None:
    """Verify a committed Average by RECOMPUTING its deterministic successor.

    ``target`` is only the caller's directory/naming anchor: Average never writes
    it. Recomputing from that anchor and the request's frozen dimension refuses
    a wrong directory, artifact family or output dimension, and compares two
    already ``resolve()``d paths so a
    symlinked project root cannot make an honest successor look foreign.
    """
    commit = result.commit_identity
    if _COUNT_DIGEST.fullmatch(result.version_identity) is None:
        return 'version'
    try:
        expected = _average_output_artifact(_average_target(target), dimension=dimension)
    except Exception:
        return 'target'
    if result.target != expected or result.entry != entry: return 'target' if result.target != expected else 'entry'
    if type(commit) is not StreamTerminal or commit.target != _normalize_target(expected) or type(commit.ordinal) is not int or commit.ordinal <= 0: return 'commit'
    try: persisted = read_provenance(expected, entry=entry)['config'][_COUNT_POLICY]; snapshot = capture_target_snapshot(expected)
    except Exception: return 'commit'
    if type(persisted) is not dict or persisted.get('operation_identity') != result.operation_identity or persisted.get('science_identity') != result.science_identity: return 'operation' if type(persisted) is not dict or persisted.get('operation_identity') != result.operation_identity else 'science'
    return None if snapshot.exists and commit.size == snapshot.size and commit.digest == snapshot.digest else 'commit'
def _recipe_refusal(
    recipe: AverageScanRecipe, code: str, *, diagnostic: str | None = None,
) -> AverageScanResult:
    return AverageScanResult(
        'REFUSED', recipe.target, recipe.entry, '', '', '', 0, (1,), (), (), None,
        code, code if diagnostic is None else diagnostic, None, None,
    )
def _error_result(plan: AverageScanPlan, error: BaseException, *, h23: bool=False, denominators=()) -> AverageScanResult:
    if isinstance(error, _AverageCancelled):
        return _result(plan, 'CANCELLED', code='AVERAGE_CANCELLED', diagnostic=_diagnostic(error), denominators=denominators)
    if isinstance(error, SourceRevisionChanged):
        return _result(plan, 'ABORTED' if h23 else 'REFUSED', code='AVERAGE_SOURCE_DRIFT', diagnostic=_diagnostic(error), denominators=denominators)
    if isinstance(error, MissingNormalizationError):
        code = 'AVERAGE_REDUCTION_MISSING_NORMALIZATION'
    elif isinstance(error, GIAllDummyError):
        code = 'AVERAGE_REDUCTION_GI_ALL_DUMMY'
    else:
        message = _diagnostic(error)
        code = message.split('(', 1)[0] if message.startswith('AVERAGE_') else 'AVERAGE_EXECUTION_FAILED' if not h23 else 'AVERAGE_H23_FAILED'
    return _result(plan, 'ABORTED' if h23 else 'REFUSED', code=code, diagnostic=_diagnostic(error), denominators=denominators)
def _external_contributor_route(
    graph: PreparedSourceExecutionGraph,
) -> tuple[object, ...]:
    """Validate the ordered HDF member intervals once for a serial pass."""

    stamp = graph.stamp
    if stamp.members or not stamp.external_members:
        return ()
    prior_stop = 0
    prior_epoch = -1
    for member in stamp.external_members:
        if (member.first < prior_stop or member.stop > stamp.frame_count
                or member.epoch <= prior_epoch):
            raise SourceRevisionChanged(
                'Average external-member interval route changed')
        prior_stop = member.stop
        prior_epoch = member.epoch
    return stamp.external_members


def _validate_contributor(
    graph: PreparedSourceExecutionGraph, index: int,
    token: threading.Event | None, external_member=None,
) -> None:
    _poll(token)
    stamp = graph.stamp
    states = []
    if stamp.members:
        member = stamp.members[index]
        states.append(member)
        if stamp.metadata_sources:
            metadata = stamp.metadata_sources[index]
            if metadata.source_path != member.path:
                raise SourceRevisionChanged(
                    'Average TIFF metadata route changed')
            if metadata.metadata_file is not None:
                states.append(metadata.metadata_file)
    else:
        states.append(stamp.file)
        if external_member is not None:
            if not (external_member.first <= index < external_member.stop):
                raise SourceRevisionChanged(
                    'Average external-member interval route changed')
            states.append(external_member.file)
    if any((not state.matches_disk() for state in states)):
        raise SourceRevisionChanged('Average contributor source changed')
    _poll(token)
def _background_fact(graph: PreparedSourceExecutionGraph, index: int, row: Mapping[str, Any], plan: FrameBackgroundPlan) -> tuple[object, ...]:
    if graph.stamp.members:
        path, selector, source_index = (graph.stamp.members[index].path, None, 0)
    else:
        path, selector, source_index = (graph.stamp.file.path, graph.dataset_paths[0] if graph.dataset_paths else None, index)
        for member in graph.stamp.external_members:
            if member.first <= index < member.stop:
                path, selector, source_index = (member.file.path, member.dataset, index - member.first)
                break
    items = []
    for key in sorted(set((item for item in (plan.metadata_key, plan.normalization_key) if item))):
        value = _metadata_value(row, key)
        _reject(value is None, 'AVERAGE_BACKGROUND_METADATA_MISSING')
        value = value.item() if isinstance(value, np.generic) else value
        if type(value) is bool:
            tagged = ('bool', value)
        elif type(value) in {int, float} and math.isfinite(float(value)):
            tagged = ('number', float(value).hex())
        elif type(value) is str and len(value.encode()) <= 4085:
            tagged = ('text', value)
        else:
            raise ValueError('AVERAGE_BACKGROUND_METADATA_INVALID')
        items.append((key, tagged))
    return (index + 1, str(Path(path).resolve(strict=False)), selector, source_index, graph.detector_shape, tuple(items))
def _load_static_mask(
    recipe: AverageScanRecipe, shape: tuple[int, int],
    token: threading.Event | None = None,
) -> np.ndarray | None:
    state = recipe.calibration.mask
    if state.status is not FactStatus.PRESENT:
        return None
    _poll(token)
    path = Path(state.source_uri)
    snapshot_limit = _static_mask_snapshot_limit(shape)
    with tempfile.TemporaryDirectory(prefix="xdart-average-mask-") as root:
        snapshot = Path(root) / ("mask" + path.suffix)
        digest = hashlib.sha256()
        copied = 0
        with path.open("rb") as source, snapshot.open("xb") as target:
            while True:
                _poll(token)
                payload = source.read(_STATIC_MASK_COPY_CHUNK_BYTES)
                if not payload:
                    break
                copied += len(payload)
                _reject(copied > snapshot_limit,
                        'AVERAGE_STATIC_MASK_FILE_TOO_LARGE')
                digest.update(payload)
                target.write(payload)
        _reject(digest.hexdigest() != state.sha256,
                'AVERAGE_STATIC_MASK_DIGEST_CHANGED')
        _poll(token)
        _qualify_static_mask_snapshot(snapshot, shape)
        _poll(token)
        value = _decode_static_mask_snapshot(snapshot)
        _poll(token)
    _reject(value.dtype.str != state.dtype or tuple(value.shape) != tuple(state.shape), 'AVERAGE_STATIC_MASK_SCHEMA_CHANGED')
    _reject(value.dtype != np.dtype(bool) or tuple(value.shape) != shape, 'AVERAGE_STATIC_MASK_SHAPE_INVALID')
    result = np.frombuffer(np.ascontiguousarray(value).tobytes(), dtype=bool).reshape(shape)
    result.setflags(write=False)
    return result
def _load_static_correction(
    recipe: AverageScanRecipe, shape: tuple[int, int],
    token: threading.Event | None = None, role: str = 'flat',
) -> np.ndarray | None:
    """Read the recipe's flat field or dark, verify its digest, and prepare it."""
    from xrd_tools.corrections import DEFAULT_MIN_FLAT_FRACTION, prepare_dark, prepare_flatfield
    from xrd_tools.io.image import read_image
    state = getattr(recipe.calibration, role)
    if state.status is not FactStatus.PRESENT:
        return None
    code = f'AVERAGE_{role.upper()}'
    _poll(token)
    path = Path(state.source_uri)
    limit = _static_mask_snapshot_limit(shape)
    with tempfile.TemporaryDirectory(prefix=f"xdart-average-{role}-") as root:
        snapshot = Path(root) / (role + path.suffix)
        digest = hashlib.sha256()
        copied = 0
        with path.open("rb") as source, snapshot.open("xb") as target:
            while True:
                _poll(token)
                payload = source.read(_STATIC_MASK_COPY_CHUNK_BYTES)
                if not payload:
                    break
                copied += len(payload)
                _reject(copied > limit, f'{code}_FILE_TOO_LARGE')
                digest.update(payload)
                target.write(payload)
        _reject(digest.hexdigest() != state.sha256, f'{code}_DIGEST_CHANGED')
        raw = (np.load(snapshot, allow_pickle=False) if snapshot.suffix.casefold() == '.npy'
               else read_image(snapshot))
    _reject(tuple(raw.shape) != tuple(shape) or tuple(raw.shape) != tuple(state.shape),
            f'{code}_SHAPE_INVALID')
    if role == 'flat':
        cutoff = DEFAULT_MIN_FLAT_FRACTION if state.min_fraction is None else state.min_fraction
        prepared = prepare_flatfield(raw, cutoff)
    else:
        prepared = prepare_dark(raw)
    result = np.ascontiguousarray(prepared, dtype=np.float32)
    result.setflags(write=False)
    return result


def _static_mask_snapshot_limit(shape: tuple[int, int]) -> int:
    pixels = int(shape[0]) * int(shape[1])
    _reject(pixels <= 0, 'AVERAGE_STATIC_MASK_SHAPE_INVALID')
    return max(
        _STATIC_MASK_COMPATIBILITY_FLOOR_BYTES,
        8 * pixels + _STATIC_MASK_HEADER_ALLOWANCE_BYTES,
    )
def _qualify_static_mask_snapshot(path: Path, shape: tuple[int, int]) -> None:
    if path.suffix.casefold() == ".npy":
        value = np.load(path, allow_pickle=False, mmap_mode="r")
        try:
            observed_shape = tuple(value.shape)
            dtype = np.dtype(value.dtype)
        finally:
            mapping = getattr(value, "_mmap", None)
            if mapping is not None:
                mapping.close()
        frame_count = 1
    else:
        layout = read_detector_image_layout(path)
        observed_shape = tuple(layout.shape)
        dtype = np.dtype(layout.dtype)
        frame_count = layout.frame_count
    _reject(
        observed_shape != tuple(shape)
        or frame_count != 1
        or dtype.kind not in "biuf"
        or dtype.itemsize > 8,
        'AVERAGE_STATIC_MASK_SCHEMA_CHANGED',
    )
def _decode_static_mask_snapshot(path: Path) -> np.ndarray:
    """Decode only the immutable file snapshot whose digest was accepted."""
    return load_mask(path)
#: Where _accumulate_metadata keeps a corrected Average's shared incidence (never an output metadata key)
_GI_INCIDENCE = '\x00gi_incidence'
def _row_value(row: Mapping[str, Any], key: str, configured: frozenset[str]) -> Any:
    return _metadata_value(row, key) if key in configured else row.get(key)
def _canonical_scalar(value: Any) -> bytes:
    value = value.item() if isinstance(value, np.generic) else value
    if value is None or type(value) in {bool, int, str}:
        return _canonical(value)
    if type(value) is float and math.isfinite(value):
        return _canonical(value)
    raise ValueError('AVERAGE_INVARIANT_METADATA_MISSING')
def _accumulate_metadata(row: Mapping[str, Any], plan: AverageScanPlan, configured: frozenset[str], sums: dict[str, list[float | int]], invariants: dict[str, tuple[bytes, Any]], first: bool) -> None:
    for key in plan.numeric_metadata_keys:
        value = _row_value(row, key, configured)
        if isinstance(value, np.generic):
            value = value.item()
        if type(value) not in {int, float} or type(value) is bool or (not math.isfinite(float(value))):
            continue
        total, compensation, denominator = sums[key]
        numeric = float(value)
        trial = total + numeric
        if abs(total) >= abs(numeric):
            compensation += total - trial + numeric
        else:
            compensation += numeric - trial + total
        _reject(not math.isfinite(trial) or not math.isfinite(compensation), 'AVERAGE_METADATA_SUM_OVERFLOW')
        sums[key] = [trial, compensation, int(denominator) + 1]
    for key in plan.invariant_metadata_keys:
        value = _row_value(row, key, configured)
        encoded = _canonical_scalar(value)
        if first:
            invariants[key] = (encoded, value.item() if isinstance(value, np.generic) else value)
        else:
            _reject(key not in invariants or invariants[key][0] != encoded, 'AVERAGE_INVARIANT_METADATA_CHANGED')
    motor = _corrected_incidence_motor(plan.recipe)
    if motor is not None:
        # GI-CORRECTIONS-1222 (I7): corrected contributors must share the applied incidence; compared value by value,
        # since the averaged metadata would hide a mismatch
        value = _row_value(row, motor, configured)
        value = value.item() if isinstance(value, np.generic) else value
        angle = float(value) if type(value) in {int, float} and type(value) is not bool else math.nan
        _reject(not math.isfinite(angle), f'AVERAGE_GI_INCIDENCE_MISSING: a corrected Average needs every frame\'s {motor}')
        if first:
            invariants[_GI_INCIDENCE] = (_canonical(angle), angle)
        else:
            shared = invariants[_GI_INCIDENCE][1]
            _reject(angle != shared, f'AVERAGE_GI_INCIDENCE_DIFFERS: a corrected Average needs one incidence, but the '
                                     f'frames\' {motor} differs ({shared:g} and {angle:g}); average frames taken at one '
                                     'angle, or turn the GI corrections off to average')


def _increment_finite_counts(counts: np.ndarray, valid: np.ndarray) -> None:
    np.add(counts, np.uint32(1), out=counts, where=valid)


def _seal_invariant_finite_counts(
    counts: np.ndarray, valid: np.ndarray | None, extent: int,
) -> None:
    value = np.uint32(extent)
    if valid is None:
        counts.fill(value)
    else:
        np.copyto(counts, value, where=valid)


def _effective_integer_thresholds(
    dtype: np.dtype, minimum: float | None, maximum: float | None,
) -> tuple[float | None, float | None]:
    if dtype.kind not in 'iu':
        return minimum, maximum
    domain = np.iinfo(dtype)
    return (
        None if minimum is not None and minimum <= domain.min else minimum,
        None if maximum is not None and maximum >= domain.max else maximum,
    )


def _direct_eiger_execution(window, extent: int) -> dict[str, Any] | None:
    fact = window.direct_chunk_fact
    if fact is None:
        return None
    from xrd_tools.sources.eiger_direct_chunk import EigerDirectChunkFact
    _reject(type(fact) is not EigerDirectChunkFact,
            'AVERAGE_DIRECT_EIGER_FACT_INVALID')
    direct = fact.direct_frames
    fallback = fact.fallback_frames
    _reject(
        any(type(value) is not int or value < 0 for value in (
            fact.workers, fact.owner_grant_bytes, fact.workspace_bytes,
            direct, fallback, fact.compressed_high_water_bytes,
        ))
        or direct + fallback != extent,
        'AVERAGE_DIRECT_EIGER_FRAME_CENSUS_INVALID',
    )
    return {item.name: getattr(fact, item.name) for item in fields(fact)}


def _average_contributors(plan: AverageScanPlan, graph: PreparedSourceExecutionGraph, window, token: threading.Event | None, progress: Callable[[str, int, int], None]) -> dict[str, Any]:
    shape, extent = (plan.detector_shape, plan.contributor_extent)
    _reject(plan.recipe.background is not None,
            'AVERAGE_BACKGROUND_AGGREGATE_PROVENANCE_UNSUPPORTED')
    external_route = _external_contributor_route(graph)
    static = _load_static_mask(plan.recipe, shape, token)
    sums = np.zeros(shape, dtype=np.float64)
    counts = np.zeros(shape, dtype=_COUNT_DTYPE)
    numeric = {key: [0.0, 0.0, 0] for key in plan.numeric_metadata_keys}
    invariants: dict[str, tuple[bytes, Any]] = {}
    configured = frozenset(_configured_roles(_thaw_reduction(plan.recipe)))
    needs_metadata = bool(
        plan.numeric_metadata_keys or plan.invariant_metadata_keys
    )
    invariant_valid = None
    scratch = valid = None
    native_dtype = np.dtype(plan.native_dtype)
    point = _point_policy(plan.recipe)
    native_plan = replace(_thaw_reduction(plan.recipe), saturation=plan.saturation)
    if point is not None:
        native_plan = replace(native_plan, flat=_load_static_correction(plan.recipe, shape, token, 'flat'))
    from xrd_tools.reduction.core import _condition_point_operand, _wants_poisson
    from xrd_tools.sources.point_images import combine_point_statistics
    point_variance = np.zeros(shape, dtype=np.float64) if point is not None and _wants_poisson(native_plan) else None
    floating_native = native_dtype.kind == 'f' or point is not None
    threshold_min, threshold_max = _effective_integer_thresholds(
        native_dtype, plan.recipe.threshold_min, plan.recipe.threshold_max,
    )
    invariant_counts = (
        point is None and not floating_native
        and not plan.recipe.mask_saturation
        and threshold_min is None
        and threshold_max is None
    )
    external_cursor = 0
    for index in range(extent):
        while (external_cursor < len(external_route)
               and index >= external_route[external_cursor].stop):
            external_cursor += 1
        external_member = (
            external_route[external_cursor]
            if external_cursor < len(external_route)
            and external_route[external_cursor].first <= index
            else None
        )
        statistics = None
        if point is None:
            _validate_contributor(graph, index, token, external_member)
            native = np.asarray(window.read_native(index))
            row = window.complete_metadata_for(index) if needs_metadata else None
            _validate_contributor(graph, index, token, external_member)
        else:
            def load(raw_index):
                external = next((member for member in external_route if member.first <= raw_index < member.stop), None)
                _validate_contributor(graph, raw_index, token, external)
                array = np.asarray(window.read_native(raw_index))
                _reject(tuple(array.shape) != shape or array.dtype.str != plan.native_dtype, 'AVERAGE_CONTRIBUTOR_LAYOUT_CHANGED')
                _validate_contributor(graph, raw_index, token, external)
                return array
            def condition(array):
                image = _condition_point_operand(array, native_plan)
                if invariant_valid is not None:
                    image[~invariant_valid] = np.nan
                elif static is not None:
                    image[static] = np.nan
                return image
            statistics = combine_point_statistics(load, point.raw_indices(index), point,
                poisson=point_variance is not None, native_transform=condition)
            native = statistics.signal
            window.finish_native_group((index + 1) * point.images_per_point)
            row = window.complete_metadata_for(index * point.images_per_point) if needs_metadata else None
        _reject(native.ndim != 2 or tuple(native.shape) != shape or native.dtype.str != (plan.native_dtype if point is None else np.dtype('float64').str) or (native.dtype.kind not in 'iuf') or (native.dtype.itemsize > 8), 'AVERAGE_CONTRIBUTOR_LAYOUT_CHANGED')
        progress('read', index + 1, extent)
        if index == 0:
            valid = np.empty(shape, dtype=bool)
            scratch = np.empty(shape, dtype=bool)
            if static is not None:
                invariant_valid = np.logical_not(static)
            static = None
        frame_valid = invariant_valid
        if not invariant_counts:
            predicates = 0
            if point is None and threshold_min is not None:
                np.greater_equal(native, threshold_min, out=valid)
                predicates += 1
            if point is None and threshold_max is not None:
                target = valid if predicates == 0 else scratch
                np.less_equal(native, threshold_max, out=target)
                if predicates:
                    np.logical_and(valid, target, out=valid)
                predicates += 1
            if floating_native:
                target = valid if predicates == 0 else scratch
                np.isfinite(native, out=target)
                if predicates:
                    np.logical_and(valid, target, out=valid)
                predicates += 1
            if point is None and plan.recipe.mask_saturation:
                detector_mask = detector_value_mask(None, native, enabled=True, saturation=plan.saturation)
                target = valid if predicates == 0 else scratch
                if detector_mask is None:
                    target.fill(True)
                else:
                    np.logical_not(detector_mask, out=target)
                if predicates:
                    np.logical_and(valid, target, out=valid)
                predicates += 1
                del detector_mask
            if invariant_valid is not None:
                if predicates:
                    np.logical_and(valid, invariant_valid, out=valid)
                else:
                    np.copyto(valid, invariant_valid)
                predicates += 1
            _reject(predicates == 0, 'AVERAGE_VALIDITY_POLICY_UNREACHABLE')
            frame_valid = valid
        with np.errstate(over='ignore', invalid='ignore'):
            if frame_valid is None:
                np.add(sums, native, out=sums)
            else:
                np.add(sums, native, out=sums, where=frame_valid)
            if point_variance is not None:
                np.add(point_variance, statistics.variance, out=point_variance, where=frame_valid)
        if floating_native:
            scratch.fill(True)
            np.isfinite(sums, out=scratch, where=frame_valid)
            _reject(not bool(scratch.all()), 'AVERAGE_PIXEL_SUM_OVERFLOW')
            if point_variance is not None:
                np.isfinite(point_variance, out=scratch, where=frame_valid)
                _reject(not bool(scratch.all()), 'AVERAGE_VARIANCE_SUM_OVERFLOW')
        if not invariant_counts:
            _increment_finite_counts(counts, frame_valid)
        if needs_metadata:
            _accumulate_metadata(
                row, plan, configured, numeric, invariants, index == 0,
            )
        progress('average', index + 1, extent)
        del native, row
    if invariant_counts:
        _seal_invariant_finite_counts(counts, invariant_valid, extent)
    del scratch, valid
    zero = counts == 0
    _reject(bool(zero.all()), 'AVERAGE_ALL_PIXELS_INVALID')
    np.divide(sums, counts, out=sums, where=~zero)
    sums[zero] = np.nan
    if point_variance is not None:
        np.divide(point_variance, counts, out=point_variance, where=~zero)
        np.divide(point_variance, counts, out=point_variance, where=~zero)
        point_variance[zero] = np.nan
    output_metadata = {}
    denominators = []
    for key in plan.numeric_metadata_keys:
        total, compensation, denominator = numeric[key]
        value = math.nan if not denominator else (float(total) + float(compensation)) / int(denominator)
        _reject(denominator and (not math.isfinite(value)), 'AVERAGE_METADATA_SUM_OVERFLOW')
        output_metadata[key] = value
        denominators.append((key, int(denominator)))
    output_metadata.update(((key, invariants[key][1]) for key in plan.invariant_metadata_keys))
    motor = _corrected_incidence_motor(plan.recipe)
    if motor is not None and _GI_INCIDENCE in invariants:
        output_metadata[motor] = invariants[_GI_INCIDENCE][1]
    metered_metadata = {key: None if type(value) is float and not math.isfinite(value) else value for key, value in output_metadata.items()}
    _reject(len(_canonical({'metadata': metered_metadata, 'denominators': denominators})) > _JSON_MAX_BYTES, 'AVERAGE_METADATA_STATE_TOO_LARGE')
    chunks = _average_count_chunks(shape)
    evidence = AverageFiniteCountsEvidence(_COUNT_POLICY, extent, shape, '<u4', _average_count_digest(counts, extent, rows=chunks[0]), int(counts.min()), int(counts.max()), int(np.count_nonzero(zero)), chunks, 'gzip', 1, True, False)
    finite = AverageFiniteCounts._from_owned_array(evidence, counts)
    return {
        'average': sums, 'zero': zero, 'metadata': output_metadata,
        'denominators': tuple(denominators), 'finite': finite,
        'direct_eiger_execution': _direct_eiger_execution(window, graph.stamp.frame_count),
        'variance': point_variance,
    }
def _scan_calibration(recipe: AverageScanRecipe):
    values = recipe.calibration.values
    if values is None:
        return (None, object(), None)
    from xrd_tools.core import PONI
    from xrd_tools.core.geometry import DetectorCalibration
    from xrd_tools.integrate.calibration import detector_calibration_to_integrator
    selection = _semantic_pairs(recipe.reduction_extra).get('energy_selection')
    wavelength = values.wavelength_m if selection is None else selection['wavelength_m']
    poni = PONI(values.dist, values.poni1, values.poni2, values.rot1, values.rot2, values.rot3, wavelength, recipe.calibration.detector_id)
    calibration = DetectorCalibration(poni, dict(recipe.calibration.detector_config), parallax=recipe.calibration.parallax)
    return (poni, detector_calibration_to_integrator(calibration), calibration)
def _reduce_average(plan: AverageScanPlan, science: dict[str, Any], token: threading.Event | None, progress: Callable[[str, int, int], None]):
    poni, integrator, calibration = _scan_calibration(plan.recipe)
    detector_values = None
    if calibration is not None:
        if calibration.parallax is None:
            detector_values = dict(calibration.poni.to_dict())
            detector_values['detector_name'] = detector_values.pop('detector', '')
            config = calibration.detector_config
            detector_values['x_pixel_size'] = config.get('pixel2')
            detector_values['y_pixel_size'] = config.get('pixel1')
        else:
            from xrd_tools.integrate.calibration import detector_calibration_record
            detector_values = detector_calibration_record(
                calibration, integrator=integrator,
            )
    frame = ScanFrame(1, image=science['average'], metadata=dict(science['metadata']), source_path=None, source_frame_index=0, background=None, mask=science['zero'])
    point = _point_policy(plan.recipe)
    if point is not None:
        frame.metadata['average_point_images'] = point.to_dict()
    provenance = {**_science_payload(plan.recipe, plan.numeric_metadata_keys, plan.invariant_metadata_keys, plan.saturation), 'science_identity': plan.science_identity, 'operation_identity': plan.operation_identity, 'source_graph_digest': plan.source_graph_digest, 'contributor_extent': plan.contributor_extent, 'metadata_denominators': science['denominators'], 'direct_eiger_eligible': plan.direct_eiger_eligible, 'direct_eiger_execution': science['direct_eiger_execution']}
    scan = Scan('average', [frame], poni=poni, integrator=integrator, output_path=plan.output_artifact, extra={'average_finite_counts': science['finite'], 'average_scan_provenance': provenance, 'detector_shape': plan.detector_shape, **({'detector_calibration': detector_values} if detector_values is not None else {})})
    selection = _semantic_pairs(plan.recipe.reduction_extra).get('energy_selection')
    if selection is not None:
        scan.wavelength = selection['wavelength_m'] * 1e10
        scan.energy = selection['energy_eV'] / 1000
        scan.extra = {**scan.extra, 'energy_selection': selection}
    progress('reduce', 0, 1)
    flat, dark = (_load_static_correction(plan.recipe, plan.detector_shape, token, role)
                  for role in ('flat', 'dark'))
    reduction = _bound_reduction(plan.recipe)
    if flat is not None:
        reduction = replace(reduction, flat=flat)
        scan.extra = {**scan.extra, 'flatfield': flat}
    if point is not None and point.operation == 'difference':
        dark = None
    if dark is not None:
        reduction = replace(reduction, dark=dark)
        scan.extra = {**scan.extra, 'darkcurrent': dark}
    if any(item is not None and item.error_model == 'poisson' and 'variance' not in item.extra
           for item in (reduction.integration_1d, reduction.integration_2d)):
        # The averaged frame is a mean of N counts: its Poisson variance is the
        # mean over N (pyFAI's floor of one count), not the mean itself. The one
        # dark subtracted from every frame adds its counts undivided.
        counts = np.asarray(science['finite'].values)
        variance = science['variance'] if science.get('variance') is not None else np.divide(np.maximum(science['average'], 1.0), counts,
                             out=np.zeros(counts.shape), where=counts > 0)
        if dark is not None:
            variance += np.clip(dark, 0.0, None)
        reduction = replace(reduction, integration_1d=_with_variance(reduction.integration_1d, variance),
                            integration_2d=_with_variance(reduction.integration_2d, variance))
    # An Average never captures angular support: no single detector footprint (COVERAGE-SUPPORT-20261013)
    reduced = run_reduction(reduction, scan, cancel_token=token, execution='chunked', retain_products=True, strict=StrictPolicy(True, True, True), angular_support=False)
    progress('reduce', 1, 1)
    if reduced.failed and type(reduced.error) is str and reduced.error.startswith('monitor ') and reduced.error.endswith('Pass StrictPolicy.graceful() to allow it.'): raise MissingNormalizationError(reduced.error)
    _reject(reduced.failed or 1 not in reduced.frames, reduced.error or 'AVERAGE_REDUCTION_FAILED')
    return (scan, frame, reduced.frames[1], provenance)
def _append_intent(plan: AverageScanPlan, graph: PreparedSourceExecutionGraph) -> AppendIntent:
    modes = required_result_modes(_derived_reduction(plan.recipe))
    return AppendIntent(plan.recipe.entry, plan.recipe.source_base or '', science_fingerprint(stable_lineage_projection(graph, target=plan.output_artifact)), plan.science_identity, tuple((f'{item.kind}:{item.key}' for item in modes)), append_source_from_execution_graph(graph, generation=1), (1,))
def _average_sink(plan: AverageScanPlan, graph: PreparedSourceExecutionGraph, document):
    run_configuration = _recipe_payload(plan.recipe)
    if plan.recipe.background is None:
        run_configuration.pop('background')
    return NexusSink.for_finite_document(plan.output_artifact, document, entry=plan.recipe.entry, lineage_intent=_append_intent(plan, graph), source_base=plan.recipe.source_base, artifact_family=artifact_family_from_source(Path(plan.recipe.target)), run_configuration_provenance=run_configuration, source_execution_provenance=source_execution_projection(graph), source_snapshots_provenance=source_snapshots_projection(graph, writer=True))
def _resolved_lineage_path(stored: str, artifact: str | Path, source_base: str) -> str:
    value = resolve_source_master(stored, scan_file=artifact, source_base=source_base)
    _reject(value is None, 'Average lineage source is unavailable')
    return str(value.resolve(strict=True))
def iter_average_contributors(path, *, entry='entry', label=1) -> Iterator[AverageContributor]:
    _reject(type(entry) is not str or not entry or '/' in entry or (entry in {'.', '..'}), 'Average lineage entry is invalid')
    _reject(type(label) is not int or type(label) is bool or label != 1, 'Average lineage supports exact logical label 1')
    artifact = str(Path(path).resolve(strict=True))
    provenance = read_provenance(artifact, entry=entry)
    config = provenance.get('config') if type(provenance) is dict else None
    average = config.get(_COUNT_POLICY) if type(config) is dict else None
    counts = get_average_finite_counts(artifact, entry=entry)
    _reject(type(average) is not dict or average.get('api_version') != _COUNT_POLICY or average.get('contributor_extent') != counts.evidence.contributor_extent, 'Average lineage provenance or extent is invalid')
    source_base, source = _read_average_lineage(artifact, entry=entry)
    extent = counts.evidence.contributor_extent
    from xrd_tools.sources.point_images import PointImagePolicy
    point = None if 'point_images' not in average else PointImagePolicy.from_dict(average['point_images'])
    _reject(source.extent != extent * (1 if point is None else point.images_per_point), 'Average lineage source extent does not match counts')
    native = _iter_native_average_contributors(source, artifact, source_base)
    if point is None:
        yield from native
        return
    for index in range(extent):
        members = tuple(next(native) for _ in range(point.images_per_point))
        used = (members[point.image_index - 1],) if point.operation == 'select' else members
        first = used[0]
        yield AverageContributor(index, index, first.source_path, first.source_frame_index,
            first.dataset_path, members[0].source_start, members[-1].source_stop,
            first.size, first.mtime_ns, used, point.to_dict())


def _iter_native_average_contributors(source, artifact, source_base):
    extent = source.extent
    if source.image_members:
        for index, member in enumerate(source.image_members):
            yield AverageContributor(index, index, _resolved_lineage_path(member.path, artifact, source_base), 0, None, member.source_start, member.source_stop, member.size, member.mtime_ns)
        return
    if source.external_members:
        for member in source.external_members:
            resolved = _resolved_lineage_path(member.path, artifact, source_base)
            for index in range(member.source_start, member.source_stop):
                yield AverageContributor(index, index, resolved, index - member.source_start, member.dataset_path, member.source_start, member.source_stop, member.size, member.mtime_ns)
        return
    _reject(len(source.dataset_paths) != 1 or extent < 1, 'Average lineage singular source is malformed')
    resolved = _resolved_lineage_path(source.path, artifact, source_base)
    for index in range(extent):
        yield AverageContributor(index, index, resolved, index, source.dataset_paths[0], index, index + 1, source.size, source.mtime_ns)
class AverageScanRunner:
    """One creating-thread owner for Average preparation through settlement."""

    def __init__(self, recipe: AverageScanRecipe) -> None:
        _reject(type(recipe) is not AverageScanRecipe,
                'AverageScanRunner requires one exact recipe', TypeError)
        self.plan = None
        self.recipe = recipe
        self._thread = threading.get_ident()
        self._state = AverageRunnerPhase.NEW
        self._result: AverageScanResult | None = None
        self._pending_token: AverageScanPending | None = None
        self._pending_owner = None; self._pending_resume = None
        self._pending_revision = 0
        self._preparation_graph = None
        self._preparation_window = None
        self._preparation_first_row = None
        self._preparation_direct_eiger_eligible = False
        self._preparation_error = None
        self._source_window = None; self._source_error = None
        self._science = self._reduction = None; self._graph = None
        self._sink = None; self._pending_abort = None
        self._publication = None
        self._cancel_token = None; self._progress_cb = None
        self._publication_gate = None
        self._gate_called = False; self._revision = 0

    @property
    def phase(self) -> AverageRunnerPhase:
        return self._state

    @property
    def pending(self) -> AverageScanPending | None:
        return self._pending_token

    def _affine(self) -> None:
        _reject(threading.get_ident() != self._thread,
                'AverageScanRunner is creating-thread affine', RuntimeError)

    def _progress(self, stage: str, completed: int, total: int) -> None:
        if self.plan is None:
            return
        self._revision += 1
        callback = self._progress_cb
        if callback is None:
            return
        try:
            callback(AverageScanProgress(
                self.plan.operation_identity, stage, completed, total,
                self._revision,
            ))
        except BaseException:
            pass

    def _terminal(self, value: AverageScanResult) -> AverageScanResult:
        value.__post_init__()
        self._result = value
        self._state = AverageRunnerPhase.TERMINAL
        self._pending_token = None
        self._pending_owner = self._pending_resume = None
        self._science = self._reduction = None
        self._preparation_graph = self._preparation_window = None
        self._preparation_first_row = self._preparation_error = None
        self._preparation_direct_eiger_eligible = False
        self._source_error = self._pending_abort = None
        return value

    def _preparation_cancelled(self) -> AverageScanResult:
        return self._terminal(AverageScanResult(
            'CANCELLED', self.recipe.target, self.recipe.entry, '', '', '', 0,
            (1,), (), (), None, 'AVERAGE_CANCELLED',
            'Average preparation cancelled', None, None,
        ))

    def _pending(
        self, phase: AveragePendingPhase, diagnostic: str, *, owner=None,
        resume=None,
    ) -> AverageScanPending:
        self._pending_revision += 1
        operation = '' if self.plan is None else self.plan.operation_identity
        token = AverageScanPending(
            operation, self._pending_revision, phase, diagnostic,
        )
        self._pending_token = token
        self._pending_owner = owner; self._pending_resume = resume
        self._state = (
            AverageRunnerPhase.OUTPUT_SETTLEMENT_PENDING
            if phase is AveragePendingPhase.OUTPUT_SETTLEMENT
            else AverageRunnerPhase.SOURCE_CLEANUP_PENDING
        )
        return token

    def _hold_source_cleanup(self, error: SourceCleanupPending, resume,
                             *, preparation: bool = False):
        phase = (AveragePendingPhase.PREPARATION_CLEANUP if preparation
                 else AveragePendingPhase.SOURCE_CLEANUP)
        return self._pending(
            phase, error.diagnostic, owner=error.owner, resume=resume,
        )

    def _preparation_failure(self, error: BaseException):
        if isinstance(error, InterruptedError) and _cancelled(self._cancel_token):
            return self._preparation_cancelled()
        diagnostic = _diagnostic(error)
        code = diagnostic.split('(', 1)[0]
        return self._terminal(_recipe_refusal(
            self.recipe,
            code if code.startswith('AVERAGE_')
            else 'AVERAGE_PREPARATION_FAILED',
            diagnostic=diagnostic,
        ))

    @staticmethod
    def _owner_is_open(owner) -> bool:
        try:
            return not bool(owner.closed)
        except BaseException:
            return True

    def _after_retained_failure_cleanup(
        self, error: BaseException, *, preparation: bool,
    ):
        if preparation:
            self._preparation_window = None
            return self._preparation_failure(error)
        self._source_window = None
        return self._terminal(_error_result(self.plan, error))

    def _retain_internal_failure(
        self, error: BaseException, *, prior_phase: AveragePendingPhase | None = None,
    ) -> AverageScanResult | AverageScanPending:
        """Convert an internal owner-path exception into revisioned settlement.

        This method deliberately performs no source close and no H23 action.
        It only retains the exact owner and publishes the next command boundary;
        the creating worker thread advances that owner when ``command`` is
        called again.  A failure in close/settlement therefore cannot escape to
        ``OperationSlot`` as a false terminal while resources remain owned.
        """

        if self._result is not None:
            return self._result
        preparation = (
            prior_phase is AveragePendingPhase.PREPARATION_CLEANUP
            or self.plan is None
        )
        owner = self._pending_owner
        if owner is None:
            owner = self._preparation_window if preparation else self._source_window
        if owner is not None and self._owner_is_open(owner):
            phase = (
                AveragePendingPhase.PREPARATION_CLEANUP
                if preparation else AveragePendingPhase.SOURCE_CLEANUP
            )
            return self._pending(
                phase,
                f"AVERAGE_SOURCE_CLEANUP_PENDING: {_diagnostic(error)}",
                owner=owner,
                resume=lambda error=error, preparation=preparation:
                    self._after_retained_failure_cleanup(
                        error, preparation=preparation,
                    ),
            )
        self._pending_owner = self._pending_resume = None
        if preparation:
            self._preparation_window = None
        else:
            self._source_window = None
        if self._sink is not None:
            if not self._gate_called and self._pending_abort is None:
                self._pending_abort = (error, 'ABORTED')
            return self._pending(
                AveragePendingPhase.OUTPUT_SETTLEMENT,
                'AVERAGE_H23_SETTLEMENT_PENDING',
            )
        if preparation:
            return self._preparation_failure(error)
        return self._terminal(_error_result(self.plan, error))

    def _prepare(self):
        self._state = AverageRunnerPhase.PREPARING
        if _cancelled(self._cancel_token):
            return self._preparation_cancelled()
        for condition, code in (
            (self.recipe.background is not None,
             'AVERAGE_BACKGROUND_AGGREGATE_PROVENANCE_UNSUPPORTED'),
            (self.recipe.live_mode, 'AVERAGE_LIVE_TERMINALITY_UNSUPPORTED'),
            (self.recipe.output_mode != 'Overwrite', 'AVERAGE_APPEND_UNSUPPORTED'),
            (self.recipe.save_xye, 'AVERAGE_NEXUS_REQUIRED'),
        ):
            if condition:
                return self._terminal(_recipe_refusal(self.recipe, code))
        return self._prepare_qualification()

    def _prepare_qualification(self):
        try:
            graph = qualify_source_execution_graph(
                _source_from_recipe(self.recipe),
                selected_motor=_selected_motor(self.recipe),
                reader_binding=_READER_BINDING,
                cancelled=None if self._cancel_token is None
                else self._cancel_token.is_set,
            )
        except SourceCleanupPending as error:
            return self._hold_source_cleanup(
                error,
                lambda owner=error.owner:
                    self._resume_preparation_qualification(owner),
                preparation=True,
            )
        except BaseException as error:
            return self._preparation_failure(error)
        return self._prepare_metadata(graph)

    def _resume_preparation_qualification(self, owner):
        try:
            graph = owner.take()
        except BaseException as error:
            return self._preparation_failure(error)
        if _cancelled(self._cancel_token):
            return self._preparation_cancelled()
        return self._prepare_metadata(graph)

    def _prepare_metadata(self, graph):
        try:
            _reject(graph.detector_shape is None or graph.native_dtype is None,
                    'AVERAGE_DETECTOR_LAYOUT_UNAVAILABLE')
            self._preparation_graph = graph
            window = open_source_execution_graph(
                graph,
                cancelled=None if self._cancel_token is None
                else self._cancel_token.is_set,
                prevalidated=True,
            )
            self._preparation_window = window
            window.__enter__()
            self._preparation_first_row = window.complete_metadata_for(0)
            if self.recipe.calibration.values is not None:
                from xrd_tools.core.energy import metadata_energy_values, resolve_acquisition_energy
                wavelength, unit = window.metadata_wavelength()
                energy_is_eV = window.metadata_energy_is_eV()
                def energies():
                    for index in range(window.extent):
                        row = (self._preparation_first_row if index == 0
                               else window.complete_metadata_for(index))
                        yield from metadata_energy_values(row, energy_is_eV=energy_is_eV, wavelength=wavelength,
                                                          wavelength_unit=unit)
                selection = resolve_acquisition_energy(
                    self.recipe.calibration.values.wavelength_m, energies())
                extras = {**_semantic_pairs(self.recipe.reduction_extra),
                          'energy_selection': selection}
                self.recipe = replace(self.recipe, reduction_extra=_freeze_pairs(extras, [0]))
            if _direct_eiger_candidate(graph):
                layout, _reason = window.eiger_direct_chunk_layout()
                self._preparation_direct_eiger_eligible = layout is not None
        except BaseException as error:
            self._preparation_error = error
        window = self._preparation_window
        if window is not None:
            try:
                window.close()
            except SourceCleanupFailed as error:
                return self._preparation_failure(error)
            except SourceCleanupPending as error:
                return self._hold_source_cleanup(
                    error, self._after_preparation_window_cleanup,
                    preparation=True,
                )
            except BaseException as error:
                return self._hold_source_cleanup(
                    SourceCleanupPending(
                        window,
                        f'AVERAGE_SOURCE_CLEANUP_PENDING: {error}',
                    ),
                    self._after_preparation_window_cleanup,
                    preparation=True,
                )
        return self._after_preparation_window_cleanup()

    def _after_preparation_window_cleanup(self):
        self._preparation_window = None
        if _cancelled(self._cancel_token):
            return self._preparation_cancelled()
        if self._preparation_error is not None:
            error, self._preparation_error = self._preparation_error, None
            return self._preparation_failure(error)
        return self._prepare_requalification()

    def _prepare_requalification(self):
        graph = self._preparation_graph
        try:
            requalify_source_execution_graph(
                _source_for_requalification(
                    _source_from_recipe(self.recipe), graph,
                ),
                graph,
                selected_motor=_selected_motor(self.recipe),
                reader_binding=_READER_BINDING,
                cancelled=None if self._cancel_token is None
                else self._cancel_token.is_set,
            )
        except SourceCleanupPending as error:
            return self._hold_source_cleanup(
                error,
                lambda owner=error.owner:
                    self._resume_preparation_requalification(owner),
                preparation=True,
            )
        except SourceRevisionChanged as error:
            return self._preparation_failure(
                ValueError('AVERAGE_SOURCE_DRIFT')
            )
        except BaseException as error:
            return self._preparation_failure(error)
        return self._finish_preparation()

    def _resume_preparation_requalification(self, owner):
        try:
            owner.take()
        except SourceRevisionChanged:
            return self._preparation_failure(
                ValueError('AVERAGE_SOURCE_DRIFT')
            )
        except BaseException as error:
            return self._preparation_failure(error)
        if _cancelled(self._cancel_token):
            return self._preparation_cancelled()
        return self._finish_preparation()

    def _finish_preparation(self):
        graph = self._preparation_graph
        try:
            self.plan = _plan_from_prepared_graph(
                self.recipe, graph,
                self._preparation_first_row,
                direct_eiger_eligible=self._preparation_direct_eiger_eligible,
            )
        except BaseException as error:
            return self._preparation_failure(error)
        self._preparation_graph = self._preparation_first_row = None
        self._state = AverageRunnerPhase.EXECUTING
        return self._execute_graph(graph)

    def start(
        self, *, cancel_token: threading.Event | None = None,
        progress_cb: Callable[[AverageScanProgress], object] | None = None,
        publication_gate: Callable[[], bool] | None = None,
    ) -> AverageScanResult | AverageScanPending:
        self._affine()
        _reject(self._state is not AverageRunnerPhase.NEW,
                'AverageScanRunner.start is one-shot', RuntimeError)
        _reject(progress_cb is not None and not callable(progress_cb),
                'Average progress callback must be callable', TypeError)
        _reject(publication_gate is not None and not callable(publication_gate),
                'Average publication gate must be callable', TypeError)
        _cancelled(cancel_token)
        self._cancel_token = (
            cancel_token if cancel_token is not None else threading.Event()
        )
        self._progress_cb = progress_cb
        self._publication_gate = publication_gate
        try:
            return self._prepare()
        except BaseException as error:
            return self._retain_internal_failure(error)

    def _execute_graph(self, graph):
        error = None
        self._graph = graph
        self._progress('qualify', 1, 1)
        try:
            self._source_window = open_source_execution_graph(
                self._graph,
                cancelled=None if self._cancel_token is None
                else self._cancel_token.is_set,
                direct_chunk_policy=_average_direct_chunk_policy(
                    self.plan, self._graph,
                ),
                prevalidated=True,
            )
            self._source_window.__enter__()
            self._science = _average_contributors(
                self.plan, self._graph, self._source_window,
                self._cancel_token, self._progress,
            )
            self._reduction = _reduce_average(
                self.plan, self._science, self._cancel_token, self._progress,
            )
        except BaseException as caught:
            error = (_AverageCancelled('Average operation cancelled')
                     if isinstance(caught, InterruptedError)
                     and _cancelled(self._cancel_token) else caught)
        if self._source_window is not None:
            try:
                self._source_window.close()
            except SourceCleanupFailed as caught:
                self._source_window = None
                return self._terminal(_error_result(self.plan, caught))
            except SourceCleanupPending as caught:
                self._source_error = error
                return self._hold_source_cleanup(
                    caught, self._after_runtime_source_cleanup,
                )
            except BaseException as caught:
                self._source_error = error
                return self._hold_source_cleanup(
                    SourceCleanupPending(
                        self._source_window,
                        f'AVERAGE_SOURCE_CLEANUP_PENDING: {caught}',
                    ),
                    self._after_runtime_source_cleanup,
                )
            self._source_window = None
        if error is not None:
            return self._terminal(_error_result(self.plan, error))
        return self._after_source_clean()

    def _after_runtime_source_cleanup(self):
        self._source_window = None
        if self._source_error is not None:
            error, self._source_error = self._source_error, None
            return self._terminal(_error_result(self.plan, error))
        return self._after_source_clean()

    def _source_state_sweep(self) -> None:
        try:
            validate_source_state_sweep(
                self._graph.stamp,
                cancelled=None if self._cancel_token is None
                else self._cancel_token.is_set,
            )
        except InterruptedError as error:
            raise (_AverageCancelled('Average operation cancelled')
                   if _cancelled(self._cancel_token) else error)
        except SourceRevisionChanged as error:
            raise SourceRevisionChanged('AVERAGE_SOURCE_DRIFT') from error

    def _target_sweep(self, expected: TargetSnapshot) -> None:
        """Refuse if the public slot changed since this operation was planned."""
        _reject(capture_target_snapshot(self.plan.output_artifact)
                != expected, 'AVERAGE_TARGET_DRIFT')

    def _terminal_abort(self, error: BaseException, disposition: str):
        value = _error_result(
            self.plan, error, h23=True,
            denominators=self._science['denominators'],
        )
        if disposition == 'CANCELLED':
            value = _result(
                self.plan, 'CANCELLED',
                code=('AVERAGE_CANCELLED' if isinstance(error, _AverageCancelled)
                      else str(error)), diagnostic=_diagnostic(error),
                denominators=self._science['denominators'],
            )
        return self._terminal(value)

    def _abort(self, error: BaseException, *, disposition: str = 'ABORTED'):
        self._pending_abort = (error, disposition)
        if self._sink is not None:
            try:
                self._sink._scan = self._sink._plan = None
                self._sink.abort(None)
            except BaseException:
                return self._pending(
                    AveragePendingPhase.OUTPUT_SETTLEMENT,
                    'AVERAGE_H23_SETTLEMENT_PENDING',
                )
        if self._publication is not None and not self._publication.abort():
            return self._pending(
                AveragePendingPhase.OUTPUT_SETTLEMENT,
                'AVERAGE_H23_SETTLEMENT_PENDING',
            )
        self._pending_abort = None
        return self._terminal_abort(error, disposition)

    def _gate(self):
        if _cancelled(self._cancel_token):
            return self._abort(
                _AverageCancelled('Average operation cancelled'),
                disposition='CANCELLED',
            )
        if self._gate_called:
            return None
        self._gate_called = True
        if self._publication_gate is None:
            return None
        try:
            accepted = self._publication_gate()
        except BaseException as error:
            return self._abort(ValueError(
                f'AVERAGE_PUBLICATION_GATE_FAILED: {_diagnostic(error)}'
            ))
        if accepted is not True:
            return self._abort(
                ValueError('AVERAGE_PUBLICATION_NOT_SEALED'),
                disposition='CANCELLED',
            )
        return None

    def _commit(self):
        try:
            facts = self._publication.publish(
                self.plan.expected_target_snapshot,
                ordinal=1,
                observe=lambda path, ordinal: _seal_published(str(path), ordinal),
            )
        except BaseException as error:
            return self._terminal(_error_result(
                self.plan, error, h23=True,
                denominators=self._science['denominators'],
            ))
        if facts.published and facts.error is not None:
            return self._terminal(_result(
                self.plan, 'PUBLISHED_UNVERIFIED',
                code='AVERAGE_PUBLISHED_UNVERIFIED',
                diagnostic=_diagnostic(facts.error),
                denominators=self._science['denominators'],
            ))
        return self._terminal(_result(
            self.plan, 'COMMITTED',
            denominators=self._science['denominators'],
            evidence=self._science['finite'].evidence,
            commit=facts.terminal,
        ))

    def _writer_pending(self):
        return self._pending(
            AveragePendingPhase.OUTPUT_SETTLEMENT,
            'AVERAGE_H23_SETTLEMENT_PENDING',
        )

    def _after_source_clean(self):
        try:
            _poll(self._cancel_token)
            self._source_state_sweep()
        except BaseException as error:
            return self._terminal(_error_result(self.plan, error))
        return self._write_after_source_sweep()

    def _write_after_source_sweep(self):
        try:
            _poll(self._cancel_token)
            self._target_sweep(self.plan.expected_target_snapshot)
            scan, frame, reduced, _provenance = self._reduction
        except BaseException as error:
            return self._terminal(_error_result(self.plan, error))
        try:
            self._publication = _FinitePublicationSession(self.plan.output_artifact)
            document = self._publication.start(
                lambda path: open_nexus_writer(
                    path, metadata=scan.to_metadata(), entry=self.plan.recipe.entry,
                    compression='gzip', overwrite=True,
                )
            )
            self._sink = _average_sink(self.plan, self._graph, document)
            self._sink.begin(scan, _bound_reduction(self.plan.recipe))
            self._progress('write', 0, 1)
            self._sink.write(frame, reduced)
            self._sink._apply_pending_extension()
            self._sink._drain_pending_record_writes(force=True)
            writer = self._sink._writer
            writer.finish(self._sink._writer_finalization(writer))
            self._progress('write', 1, 1)
        except WriterIncomplete:
            return self._writer_pending()
        except BaseException as error:
            return self._abort(error)
        return self._after_writer_finished()

    def _after_writer_finished(self):
        if not self._publication.close_document():
            return self._writer_pending()
        try:
            self._source_state_sweep()
        except BaseException as error:
            return self._abort(error)
        return self._commit_after_writer_source_sweep()

    def _commit_after_writer_source_sweep(self):
        gated = self._gate()
        return gated if gated is not None else self._commit()

    def _retry_output_once(self):
        if self._pending_abort is not None:
            error, disposition = self._pending_abort
            return self._abort(error, disposition=disposition)
        return self._retry_writer_once()

    def _retry_writer_once(self):
        sink = self._sink
        if _cancelled(self._cancel_token):
            return self._abort(
                _AverageCancelled('Average operation cancelled'),
                disposition='CANCELLED',
            )
        try:
            sink._writer.finish()
        except WriterIncomplete:
            return self._writer_pending()
        except BaseException as error:
            return self._abort(error)
        if not self._publication.close_document():
            return self._writer_pending()
        try:
            self._source_state_sweep()
        except BaseException as error:
            return self._abort(error)
        return self._commit_after_writer_source_sweep()

    def command(
        self, command: AverageCommand, pending: AverageScanPending,
    ) -> AverageScanResult | AverageScanPending:
        self._affine()
        _reject(type(command) is not AverageCommand,
                'Average command is invalid', TypeError)
        _reject(pending is not self._pending_token,
                'Average pending token is stale', RuntimeError)
        _reject(self._state not in {
                    AverageRunnerPhase.SOURCE_CLEANUP_PENDING,
                    AverageRunnerPhase.OUTPUT_SETTLEMENT_PENDING,
                }, 'Average runner has no pending owner', RuntimeError)
        try:
            return self._command_once(command, pending)
        except BaseException as error:
            return self._retain_internal_failure(
                error, prior_phase=pending.phase,
            )

    def _command_once(
        self, command: AverageCommand, pending: AverageScanPending,
    ) -> AverageScanResult | AverageScanPending:
        if command in {AverageCommand.CANCEL, AverageCommand.CLOSE}:
            if self._cancel_token is not None and not self._gate_called:
                self._cancel_token.set()
        owner, resume = self._pending_owner, self._pending_resume
        self._pending_token = None
        if owner is not None:
            try:
                owner.close()
            except SourceCleanupFailed as error:
                self._pending_owner = self._pending_resume = None
                self._state = AverageRunnerPhase.EXECUTING
                if pending.phase is AveragePendingPhase.PREPARATION_CLEANUP:
                    self._preparation_window = None
                    return self._preparation_failure(error)
                self._source_window = self._source_error = None
                return self._terminal(_error_result(self.plan, error))
            except SourceCleanupPending as error:
                return self._hold_source_cleanup(
                    error, resume,
                    preparation=(pending.phase
                                 is AveragePendingPhase.PREPARATION_CLEANUP),
                )
            except BaseException as error:
                wrapped = SourceCleanupPending(
                    owner, f'AVERAGE_SOURCE_CLEANUP_PENDING: {error}',
                )
                return self._hold_source_cleanup(
                    wrapped, resume,
                    preparation=(pending.phase
                                 is AveragePendingPhase.PREPARATION_CLEANUP),
                )
            if not getattr(owner, 'closed', False):
                wrapped = SourceCleanupPending(
                    owner, 'AVERAGE_SOURCE_CLEANUP_PENDING',
                )
                return self._hold_source_cleanup(
                    wrapped, resume,
                    preparation=(pending.phase
                                 is AveragePendingPhase.PREPARATION_CLEANUP),
                )
            self._pending_owner = self._pending_resume = None
            self._state = AverageRunnerPhase.EXECUTING
            return resume()
        self._state = AverageRunnerPhase.EXECUTING
        if command in {AverageCommand.CANCEL, AverageCommand.CLOSE}:
            # Once publication has been sealed, or an earlier failure already
            # selected rollback, cleanup commands must finish that exact
            # settlement direction.  They cannot replace it with a new abort.
            if self._gate_called or self._pending_abort is not None:
                return self._retry_output_once()
            return self._abort(
                _AverageCancelled('Average operation cancelled'),
                disposition='CANCELLED',
            )
        return self._retry_output_once()

    def close(self):
        self._affine()
        if self._state is AverageRunnerPhase.CLOSED:
            return self._result
        if self._pending_token is not None:
            outcome = self.command(AverageCommand.CLOSE, self._pending_token)
            if type(outcome) is AverageScanPending:
                return outcome
        self._state = AverageRunnerPhase.CLOSED
        return self._result
