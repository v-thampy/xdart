from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from xrd_tools.core.scan import SourceKind, SourceSpec
from xrd_tools.io import open_scan
from xrd_tools.session.run_configuration import RunIntent, ThresholdIntent
from xrd_tools.session.run_intent_profile import dump_run_intent_profile
from xrd_tools.sources.selection import DirectorySourceSpec


def _fixture(root):
    root.mkdir(exist_ok=True)
    poni = root / 'cal.poni'
    poni.write_text('poni_version: 2\nDetector: Pilatus100k\nDetector_config: {}\nDistance: 0.1234\nPoni1: 0.01\nPoni2: 0.03\nRot1: 0\nRot2: 0\nRot3: 0\nWavelength: 1e-10\n')
    source = root / 'raw.h5'
    with h5py.File(source, 'w') as handle:
        handle.attrs['creator'] = 'NXWriter'
        detector = handle.create_group('entry/instrument/detector')
        images = detector.create_dataset('data', data=np.full((2, 195, 487), 100, np.uint16))
        images.attrs['signal_type'] = 'detector'
        data = handle.create_group('entry/data')
        data.attrs['NX_class'] = 'NXdata'
        data.attrs['signal'] = 'image'
        data['image'] = images
        data.create_dataset('i0', data=[2., 4.])
        handle.create_dataset('entry/end_time', data=np.bytes_('2026-10-02T00:00:00'))
    return RunIntent(source_spec=SourceSpec(source, SourceKind.NEXUS_STACK),
        project_root=str(root), poni_file=str(poni), save_path=str(root / 'old'),
        max_cores=2, processing_mode='Int 2D',
        bai_1d_args={'npt': 32, 'method': 'histogram', 'unit': 'q_A^-1'},
        bai_2d_args={'npt_rad': 32, 'npt_azim': 12, 'method': 'histogram', 'unit': 'q_A^-1'})


@pytest.mark.parametrize('mode', ['Int 1D', 'Int 2D'])
def test_int_replay_uses_the_same_admitted_assets_and_native_reducer(tmp_path, mode):
    from xrd_tools.notebooks.int_replay import run_int_replay
    from dataclasses import replace
    from xdart.gui.tabs.scattering.output_preflight import _load_scientific_assets, native_int_reduction_plan
    from xrd_tools.integrate.calibration import detector_calibration_to_integrator
    from xrd_tools.reduction import NexusSink, run_reduction
    from xrd_tools.sources import open_source
    intent = _fixture(tmp_path / 'project')
    intent.processing_mode = mode
    intent.bai_1d_args['monitor'] = 'I0'
    intent.bai_2d_args['monitor'] = 'I0'
    shape = (195, 487)
    for name, array in (('dark', np.full(shape, 3.1)), ('flat', np.full(shape, 2.3)),
                        ('mask', np.zeros(shape, bool))):
        path = tmp_path / 'project' / (name + '.npy')
        np.save(path, array)
        setattr(intent, name + '_file', str(path))
    intent.threshold = ThresholdIntent(apply_threshold=True, threshold_min=0, threshold_max=200)
    assets = _load_scientific_assets(intent)
    configuration = intent.clone_candidate().freeze(generation=1)
    plan = replace(native_int_reduction_plan(configuration, companion_modes_2d=True),
                   mask=assets.mask, dark=assets.dark, flat=assets.flat)
    source = open_source(intent.source_spec)
    baseline = tmp_path / 'baseline.nexus'
    try:
        scan = source.to_scan(poni=assets.poni,
            integrator=detector_calibration_to_integrator(assets.detector_calibration))
        run_reduction(plan, scan, NexusSink(baseline, create_new=True), executor=2)
    finally:
        source.close()
    raw_hash = hashlib.sha256(Path(intent.source_spec.uri).read_bytes()).hexdigest()
    encoded = json.loads(dump_run_intent_profile(intent))
    outputs = run_int_replay(encoded, data_root=intent.project_root,
                             output_root=Path(intent.project_root) / 'replay')
    assert len(outputs) == 1
    expected, actual = open_scan(baseline), open_scan(outputs[0])
    for label in expected.frame_indices:
        first, second = expected.get_1d(label), actual.get_1d(label)
        np.testing.assert_array_equal(first.q, second.q)
        np.testing.assert_array_equal(first.intensity, second.intensity)
        if mode == 'Int 2D':
            np.testing.assert_array_equal(expected.get_2d(label).intensity, actual.get_2d(label).intensity)
    assert hashlib.sha256(Path(intent.source_spec.uri).read_bytes()).hexdigest() == raw_hash
    assert not (Path(intent.project_root) / 'old').exists()
    before = outputs[0].read_bytes()
    with pytest.raises(FileExistsError):
        run_int_replay(encoded, data_root=intent.project_root,
                       output_root=Path(intent.project_root) / 'replay')
    assert outputs[0].read_bytes() == before


def test_int_replay_live_refusal_and_relocated_project(tmp_path):
    from xrd_tools.notebooks.int_replay import run_int_replay
    import shutil
    intent = _fixture(tmp_path / 'original')
    encoded = json.loads(dump_run_intent_profile(intent))
    relocated = tmp_path / 'relocated'
    shutil.copytree(intent.project_root, relocated)
    outputs = run_int_replay(encoded, data_root=relocated, output_root=relocated / 'replay')
    assert len(outputs) == 1 and outputs[0].is_file()
    assert not (Path(intent.project_root) / 'replay').exists()
    intent.live_mode = True
    with pytest.raises(ValueError, match='LIVE_REPLAY_UNAVAILABLE'):
        run_int_replay(json.loads(dump_run_intent_profile(intent)), data_root=relocated,
                       output_root=relocated / 'live')
    assert not (relocated / 'live').exists()


def test_int_replay_directory_uses_native_scan_grouping(tmp_path):
    from xrd_tools.notebooks.int_replay import run_int_replay
    intent = _fixture(tmp_path / 'project')
    raw = tmp_path / 'project' / 'inputs'
    raw.mkdir()
    import shutil
    shutil.copyfile(intent.source_spec.uri, raw / 'scan1.h5')
    shutil.copyfile(intent.source_spec.uri, raw / 'scan2.h5')
    intent.source_spec = DirectorySourceSpec(raw, suffixes=('.h5',))
    outputs = run_int_replay(json.loads(dump_run_intent_profile(intent)),
                             data_root=intent.project_root,
                             output_root=Path(intent.project_root) / 'directory')
    assert len(outputs) == 2
    assert len(set(outputs)) == 2
    assert all(len(open_scan(path).frame_indices) == 2 for path in outputs)


def test_int_replay_writes_a_recursive_folder_flat_with_the_runs_names(tmp_path):
    # Maintainer, 2026-10-26, "yes" to the replay writing flat as a directory Run does: a scan name found in two
    # folders is named after each folder (run_plan.name_output_groups), any other keeps its own.
    from xrd_tools.notebooks.int_replay import run_int_replay
    import shutil
    intent = _fixture(tmp_path / 'project')
    raw = tmp_path / 'project' / 'inputs'
    for folder in ('data', 'live_test'):
        (raw / folder).mkdir(parents=True)
        shutil.copyfile(intent.source_spec.uri, raw / folder / 'scan1.h5')
    shutil.copyfile(intent.source_spec.uri, raw / 'other.h5')
    intent.source_spec = DirectorySourceSpec(raw, recursive=True, suffixes=('.h5',))
    output_root = Path(intent.project_root) / 'replayed'
    outputs = run_int_replay(json.loads(dump_run_intent_profile(intent)), data_root=intent.project_root,
                             output_root=output_root)
    assert sorted(Path(path).relative_to(output_root).as_posix() for path in outputs) == [
        'data_scan1_int2d.nexus', 'live_test_scan1_int2d.nexus', 'other_int2d.nexus']


def test_legacy_gi_profile_new_run_integrates_current_exit_angle_axes():
    from xdart.gui.tabs.scattering.output_preflight import native_int_reduction_plan
    from xrd_tools.core.containers import PONI
    from xrd_tools.corrections.grazing import (
        GI_EXIT_ANGLE_CONVENTION, LEGACY_GI_EXIT_ANGLE_CONVENTION,
    )
    from xrd_tools.integrate.gid import create_fiber_integrator
    from xrd_tools.reduction import core
    from xrd_tools.session.run_configuration import GIIntent
    from xrd_tools.session.run_intent_profile import load_run_intent_profile

    intent = RunIntent(
        source_spec=SourceSpec(Path('/data/frame.tif'), SourceKind.IMAGE_FILE),
        gi=GIIntent(enabled=True, incidence_motor='Manual', th_val=0.2,
                    mode_1d='exit_angle', mode_2d='exit_angles'),
    )
    profile = json.loads(dump_run_intent_profile(intent))
    profile['intent']['gi'].pop('gi_exit_angle_convention')
    restored = load_run_intent_profile(json.dumps(profile))
    assert restored.gi.gi_exit_angle_convention == LEGACY_GI_EXIT_ANGLE_CONVENTION
    plan = native_int_reduction_plan(restored.freeze())
    assert plan.gi.gi_exit_angle_convention == GI_EXIT_ANGLE_CONVENTION

    poni = PONI(dist=0.2, poni1=0.02, poni2=0.02,
                wavelength=1e-10, detector='Pilatus100k')
    integrator = create_fiber_integrator(poni, incident_angle=0.2)
    image = np.ones((195, 487), dtype=np.float32)
    result_1d = core._run_gi_1d(
        image, integrator, plan.integration_1d, plan.gi, mask=None,
        incident_angle=0.2, normalization_factor=None,
    )
    result_2d = core._run_gi_2d(
        image, integrator, plan.integration_2d, plan.gi, mask=None,
        incident_angle=0.2, normalization_factor=None,
    )
    assert result_1d.intensity.shape == (1000,)
    assert result_2d.intensity.shape == (1000, 360)
    assert np.isfinite(result_1d.intensity).any()
    assert np.isfinite(result_2d.intensity).any()


@pytest.mark.parametrize('mode', ['Int 1D', 'Int 1D (XYE)'])
def test_int_replay_background_uses_the_shared_submission_owner(tmp_path, mode):
    from xrd_tools.notebooks.int_replay import run_int_replay
    from xrd_tools.reduction import FrameBackgroundPlan
    from fabio.tifimage import TifImage
    intent = _fixture(tmp_path / 'project')
    intent.processing_mode = mode
    path = Path(intent.project_root) / 'background.tif'
    TifImage(data=np.full((195, 487), 10, np.uint16)).write(str(path))
    intent.background = FrameBackgroundPlan(mode='Single BG File', locator=str(path), scale=2.0)
    encoded = json.loads(dump_run_intent_profile(intent))
    outputs = run_int_replay(encoded, data_root=intent.project_root,
                             output_root=Path(intent.project_root) / 'background-replay')
    intent.background = FrameBackgroundPlan()
    reference = run_int_replay(json.loads(dump_run_intent_profile(intent)),
                              data_root=intent.project_root,
                              output_root=Path(intent.project_root) / 'without-background')
    if mode == 'Int 1D (XYE)':
        assert len(outputs) == 2 and all(path.name.startswith('iq_') for path in outputs)
        actual = np.loadtxt(outputs[0])[:, 1]
        expected = np.loadtxt(reference[0])[:, 1]
    else:
        actual = open_scan(outputs[0]).get_1d(0).intensity
        expected = open_scan(reference[0]).get_1d(0).intensity
    np.testing.assert_allclose(actual, expected * .8, rtol=2e-7)


def test_int_replay_of_a_tiff_series_reads_its_frame_shape_like_the_run(tmp_path):
    """GI-TIFF-REPLAY (his "Fix it here (Rec.)", 2026-11-28): a TIFF series' execution graph carries no frame shape or
    dtype; the replay takes them from the first frame, as the GUI Run does, instead of failing before it reduces."""
    import fabio
    from xrd_tools.notebooks.int_replay import run_int_replay
    from xrd_tools.session.run_configuration import GIIntent
    from xrd_tools.session.run_intent_profile import dump_run_intent_profile
    shape = (195, 487)
    raw = tmp_path / 'raw'
    raw.mkdir()
    poni = tmp_path / 'cal.poni'
    poni.write_text('poni_version: 2\nDetector: Pilatus100k\nDetector_config: {}\nDistance: 0.15\nPoni1: 0.012\n'
                    'Poni2: 0.04\nRot1: 0.0\nRot2: 0.0\nRot3: 0.0\nWavelength: 1.0e-10\n')
    for k, theta in enumerate((0.15, 0.2)):
        (raw / f'scan_{k:04d}.txt').write_text(f'# Counters\nI0 = {1000 + k}\n# Motors\nth = {theta}, energy = 10.0\n'
                                               'User: energy, time: Mon Jan 15 10:30:00 2024  # Temp\n')
        image = (np.random.default_rng(k).poisson(60, shape) + 5).astype(np.uint16)
        fabio.tifimage.TifImage(data=image).write(str(raw / f'scan_{k:04d}.tif'))
    for gi in (GIIntent(), GIIntent(enabled=True, incidence_motor='th', mode_1d='q_oop', mode_2d='qip_qoop')):
        intent = RunIntent(source_spec=DirectorySourceSpec(raw, suffixes=('.tif',), metadata_format='txt'),
                           poni_file=str(poni), project_root=str(raw), save_path=str(tmp_path / 'old'),
                           processing_mode='Int 1D', max_cores=1, gi=gi,
                           bai_1d_args={'npt': 40, 'method': 'numpy', 'unit': 'q_A^-1'},
                           bai_2d_args={'npt_rad': 30, 'npt_azim': 24, 'method': 'numpy'})
        output_root = raw / ('gi_replay' if gi.enabled else 'replay')
        outputs = run_int_replay(json.loads(dump_run_intent_profile(intent)), data_root=raw, output_root=output_root)
        assert len(outputs) == 1
        assert tuple(open_scan(outputs[0]).frame_indices) == (1, 2)
