"""Finite direct-beam oracle: ray/plane intersection, independent of fitter."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from xrd_tools.core.geometry.diffractometer import ImageOrientation
from xrd_tools.integrate.direct_beam import calibrate_direct_beam, calibrate_direct_beam_scan


def beam_images(angles, *, shape=(45, 161), pitches=(120e-6, 80e-6),
                distance=.08, zero=7., motion='horizontal', centre=None,
                widths=(1.6, 1.6), peak=4000., background=True):
    # Lab ray (0,0,1) meets plane normal n at r = D*ray/(ray.n).
    # Its projection along the detector's rotated in-plane axis is the pixel shift.
    axis = 1 if motion == 'horizontal' else 0
    origin = (np.array(shape)[::-1] - 1) / 2 if centre is None else np.array(centre)
    expected, images = [], []
    yy, xx = np.indices(shape)
    for angle in angles:
        theta = np.deg2rad(angle-zero)
        normal = np.array([np.sin(theta), 0., np.cos(theta)])
        tangent = np.array([np.cos(theta), 0., -np.sin(theta)])
        ray = np.array([0., 0., 1.])
        hit = distance * ray / np.dot(ray, normal)
        pixel = origin[0 if axis == 1 else 1] + np.dot(hit, tangent) / pitches[axis]
        x, y = (pixel, origin[1]) if axis == 1 else (origin[0], pixel)
        image = ((12 + .015*xx + .02*yy if background else np.zeros(shape))
                 + peak*np.exp(-.5*(((xx-x)/widths[0])**2+((yy-y)/widths[1])**2)))
        images.append(image)
        expected.append(pixel)
    return images, np.array(expected), tuple(origin)


def config(shape=(45, 161), pitches=(120e-6, 80e-6)):
    return dict(pixel1=pitches[0], pixel2=pitches[1], max_shape=shape)


def run(angles, images, beam=(80, 22), **kwargs):
    return calibrate_direct_beam(angles, images, detector='Detector',
                               detector_config=config(), beam_pixel=beam,
                               angle_zero_deg=7., **kwargs)


@pytest.mark.parametrize('motion,shape,pitches', [
    ('horizontal', (45,161), (120e-6,80e-6)),
    ('vertical', (171,39), (55e-6,130e-6)),
])
def test_geometry_and_original_pairing(motion, shape, pitches):
    angles = np.array([8.1, 7.7, 7.13, 7., 6.82, 6.2, 5.7])
    images, expected, beam = beam_images(angles, shape=shape, pitches=pitches, motion=motion)
    originals = [im.copy() for im in images]
    images[2] = None
    images[4] = np.zeros(shape)
    for image in images:
        if image is not None:
            image.flags.writeable = False
    ids = [f'point-{k*3}' for k in range(len(images))]
    result = calibrate_direct_beam(angles, iter(images), detector='Detector',
        detector_config=config(shape,pitches), beam_pixel=beam, motion=motion,
        angle_zero_deg=7., frame_ids=ids)
    assert result.distance_m == pytest.approx(.08, rel=2e-5)
    assert result.distance_mm == pytest.approx(80., rel=2e-5)
    assert result.distance_std_m >= 0
    assert result.motion_sign == -1
    assert result.slope_deg_per_pixel < 0
    np.testing.assert_array_equal(result.angles_deg, angles)
    assert result.frame_ids == tuple(ids)
    np.testing.assert_array_equal(result.used, [1,1,0,1,0,1,1])
    np.testing.assert_allclose(result.centres_px[result.used], expected[result.used], atol=2e-4)
    np.testing.assert_allclose(result.residuals_px[result.used], 0, atol=2e-4)
    assert 'missing' in result.rejection_reasons[2]
    assert 'peak' in result.rejection_reasons[4]
    for index in [0,1,3,5,6]:
        np.testing.assert_array_equal(images[index], originals[index])


def test_pixel_zero_and_clipped_strip():
    angles = np.array([7., 6.8, 6.5, 6.1])
    images, expected, _ = beam_images(angles, centre=(0,0))
    result = run(angles, images, beam=(0,0))
    assert result.used.all()
    assert result.centres_px[0] == pytest.approx(0., abs=1e-4)
    assert result.distance_m == pytest.approx(.08, rel=2e-5)
    np.testing.assert_allclose(result.centres_px, expected, atol=2e-4)


@pytest.mark.parametrize('orientation', [ImageOrientation(rotation=90),
    ImageOrientation(transpose=True,flip_vertical=True),
    ImageOrientation(flip_horizontal=True), ImageOrientation(rotation=180)])
def test_orientation_binning_mask_roi(orientation):
    from pyFAI.detectors import Detector
    angles = np.array([8.,7.2,7.,6.3,6.])
    images, expected, beam = beam_images(angles)
    det = Detector(pixel1=60e-6, pixel2=40e-6, max_shape=(90,322))
    # Coordinates/mask/ROI supplied in the oriented frame. The strip seed is deliberately
    # approximate, so it must not fix the intercept geometrically.
    marker = np.zeros(images[0].shape); marker[22,80] = 1
    y,x = np.argwhere(orientation.apply(marker))[0]
    shape = orientation.apply(marker).shape
    mask = np.zeros(shape,bool); mask[0,0] = True
    result = calibrate_direct_beam(angles, images, detector=det,
        beam_pixel=(x,y), orientation=orientation,
        motion='vertical' if orientation.swaps_axes else 'horizontal',
        angle_zero_deg=7., mask=mask, roi=(0,0,shape[1],shape[0]))
    assert result.distance_m == pytest.approx(.08, rel=2e-5)
    assert result.pixel_pitch_m == pytest.approx(80e-6)
    assert result.image_shape == shape
    assert det.shape == (90,322) and det.pixel2 == 40e-6  # not mutated
    axis = 0 if orientation.swaps_axes else 1
    coordinate_image = np.broadcast_to(np.arange(161), (45,161))
    transformed = orientation.apply(coordinate_image)
    direction = np.sign(np.diff(transformed, axis=axis).mean())
    assert result.motion_sign == -direction


def test_oriented_mask_and_roi_exclude_the_correct_pixel():
    angles = [8.,7.5,7.,6.5,6.]
    images, _, _ = beam_images(angles)
    orientation = ImageOrientation(rotation=90)
    mask = np.zeros((161,45), bool)
    mask[80,22] = True
    result = run(angles,images,beam=(22,80),orientation=orientation,motion='vertical',
                 roi=(19,45,26,116),mask=mask)
    assert result.distance_m == pytest.approx(.08,rel=2e-5)
    np.testing.assert_array_equal(result.used,[1,1,0,1,1])


@pytest.mark.parametrize('damage', ['nan','negative','mask','saturation'])
def test_invalid_beam_core_rejected(damage):
    angles = np.array([8.,7.5,7.,6.5,6.])
    images, _, _ = beam_images(angles)
    kwargs = {}
    if damage == 'mask':
        mask = np.zeros(images[0].shape,bool); mask[:,80] = True
        kwargs['mask'] = mask
    elif damage == 'saturation':
        images[2][22,80] = 10000
        kwargs['saturation'] = 9000
    else:
        images[2][22,80] = np.nan if damage == 'nan' else -1
    result = run(angles, images, **kwargs)
    assert result.distance_m == pytest.approx(.08, rel=2e-5)
    assert not result.used[2]
    assert result.rejection_reasons[2]


def test_integer_saturation_and_bad_shape():
    angles = [8,7.5,7,6.5,6]
    images, _, _ = beam_images(angles)
    images[2] = images[2].astype('uint16'); images[2][22,80] = 65535
    images[3] = np.zeros((3,3))
    result = run(angles,images)
    assert 'saturat' in result.rejection_reasons[2]
    assert 'shape' in result.rejection_reasons[3]


@pytest.mark.parametrize('damage', ['static_only', 'saturation', 'core'])
def test_masked_uint32_sentinel_is_not_valid_saturation(damage):
    angles = [8., 7.5, 7., 6.5, 6.]
    images, _, _ = beam_images(angles)
    # Corrected counts above 65535 are valid; the acquisition cutoff is explicit.
    images = [(image * 25).astype('uint32') for image in images]
    mask = np.zeros(images[0].shape, bool)
    mask[22, 12] = True
    for image in images:
        image[22, 12] = np.iinfo('uint32').max
    expected = np.ones(5, bool)
    if damage == 'saturation':
        images[1][22, 20] = 200000  # Unmasked and away from the beam core.
        expected[1] = False
    elif damage == 'core':
        mask[22, 80] = True
        images[2][22, 80] = np.iinfo('uint32').max
        expected[2] = False
    result = run(angles, images, mask=mask, saturation=200000)
    np.testing.assert_array_equal(result.used, expected)
    assert result.distance_m == pytest.approx(.08, rel=1e-4)
    assert result.intercept_px == pytest.approx(80., abs=.001)
    if damage == 'saturation':
        assert 'saturated' in result.rejection_reasons[1]
    elif damage == 'core':
        assert 'masked/gap' in result.rejection_reasons[2]
    # Only the explicit mask can exclude this unregistered sentinel from saturation checks.
    with pytest.raises(ValueError, match='saturated pixels'):
        run(angles, images, saturation=200000)


def test_linear_notebook_comparison():
    angles = np.array([7.15,7.08,7.,6.97,6.88])
    images, centres, _ = beam_images(angles)
    tangent = run(angles,images)
    linear = run(angles,images,model='linear')
    slope, intercept = np.polyfit(centres,angles,1)
    notebook = 80e-6/np.tan(abs(slope)*np.pi/180)
    assert linear.distance_m == pytest.approx(notebook,rel=2e-6)
    assert linear.distance_m == pytest.approx(tangent.distance_m,rel=1e-5)
    assert linear.slope_deg_per_pixel == pytest.approx(slope,rel=2e-6)


@pytest.mark.parametrize('angles,images,message', [
    ([7,7,7],[np.ones((45,161))]*3,'distinct'),
    ([6,7],[np.ones((45,161))]*2,'three'),
    ([6,np.nan,8],[np.ones((45,161))]*3,'finite'),
    ([6,7,8],[np.ones((45,161))]*3,'usable'),
    ([6,7,8],[], 'length'),
])
def test_invalid_scans(angles,images,message):
    with pytest.raises(ValueError,match=message): run(angles,images)


def test_geometry_requires_explicit_zero_and_uniform_flat_detector():
    from pyFAI.detectors import detector_factory
    with pytest.raises(ValueError,match='angle_zero'):
        calibrate_direct_beam([0,1,2],[],detector='Pilatus100k',beam_pixel=(243,97))
    for name in ['Aarhus','ImXPadS10']:
        with pytest.raises(ValueError,match='uniform.*flat|flat.*uniform'):
            calibrate_direct_beam([0,1,2],[],detector=detector_factory(name),
                                 beam_pixel=(0,0),angle_zero_deg=0)


def test_real_spec_raw_and_repetition(tmp_path):
    angles = [8.,7.2,7.,6.3,6.]
    images, _, _ = beam_images(angles)
    spec = tmp_path/'scan'
    spec.write_text('#F scan\n#O0 del\n\n#S 23 ascan del 0 1 4 1\n#P0 99\n#N 2\n#L del  I0\n'
                    +'\n'.join(f'{a} 1' for a in [0,0,0,0,0])
                    +'\n\n#S 23 ascan del 8 6 4 1\n#P0 99\n#N 2\n#L del  I0\n'
                    +'\n'.join(f'{a} 1' for a in angles)+'\n')
    for i,im in enumerate(images):
        if i != 2:
            with (tmp_path/f'beam_{i+1:03d}.raw').open('wb') as f:
                f.write(b'header!!'); f.write(im.astype('<i4').tobytes())
    result = calibrate_direct_beam_scan(spec,'23.2',image_dir=tmp_path,
        filename_template='beam_{point:03d}.raw',point_index_origin=1,
        detector='Detector',detector_config=config(),beam_pixel=(80,22),angle_zero_deg=7.,
        reader_options={'detector_shape':(45,161),'raw_dtype':'<i4','raw_header_skip':8})
    np.testing.assert_array_equal(result.angles_deg,angles)
    assert result.point_ids == tuple(('23.2',i) for i in range(1,6))
    assert result.frame_ids[2] == tmp_path/'beam_003.raw'
    assert 'FileNotFoundError' in result.rejection_reasons[2]
    assert result.distance_m == pytest.approx(.08,rel=1e-4)
    with pytest.raises(ValueError,match='scanned column'):
        calibrate_direct_beam_scan(spec,'23.2',images=images,motor='nu',
            detector='Detector',detector_config=config(),beam_pixel=(80,22),angle_zero_deg=7.)


@pytest.mark.parametrize('kind',['tiff','hdf5'])
def test_format_reader_and_exact_frame_references(tmp_path,kind):
    angles = [8.,7.2,7.,6.3,6.]
    images, _, _ = beam_images(angles)
    if kind == 'tiff':
        import tifffile
        refs=[]
        for i,image in enumerate(images):
            path=tmp_path/f'{i}.tiff'; tifffile.imwrite(path,image.astype('float32')); refs.append(path)
    else:
        import h5py
        path=tmp_path/'frames.h5'
        with h5py.File(path,'w') as f: f['custom/data']=np.array(images)
        refs=[(path,i,'/custom/data') for i in range(5)]
    result=run(angles,iter(refs))
    assert result.frame_ids == tuple(refs)
    assert result.distance_m == pytest.approx(.08,rel=2e-5)
    if kind == 'hdf5':
        refs[2]=(path,99,'/custom/data')
        result=run(angles,refs)
        assert not result.used[2] and result.rejection_reasons[2]


@pytest.mark.parametrize('layout', ['nexus', 'external_link', 'bluesky'])
def test_nexus_native_references_and_streams_preserve_selected_rows(tmp_path, layout):
    import h5py
    from xrd_tools.io.image import read_image
    from xrd_tools.io.nexus import open_nexus_image_stack
    from xrd_tools.sources import ContainerCursor

    angles = np.array([8., 7.5, 7., 6.5, 6.])
    images = np.asarray(beam_images(angles)[0])
    images = (images * 25).astype('uint32')
    mask = np.zeros(images.shape[1:], bool)
    mask[22, 12] = True
    images[:, 22, 12] = np.iinfo('uint32').max
    path = tmp_path / 'beam_master.h5'
    if layout == 'external_link':
        part = tmp_path / 'beam_data_000001.h5'
        with h5py.File(part, 'w') as f:
            f['entry/data/data'] = images
    with h5py.File(path, 'w') as f:
        entry = f.create_group('entry')
        entry.attrs['NX_class'] = 'NXentry'
        data = entry.create_group('data')
        data.attrs['NX_class'] = 'NXdata'
        data.attrs['signal'] = 'image'
        if layout == 'external_link':
            data['image'] = h5py.ExternalLink(part.name, '/entry/data/data')
            entry['instrument/detector/detectorSpecific/nimages'] = 1
        else:
            data['image'] = images
        if layout == 'bluesky':
            f.attrs['creator'] = 'NXWriter'
            entry['end_time'] = np.bytes_('2026-09-23T00:00:00')
            entry['instrument/bluesky/metadata/motors'] = np.bytes_('!!python/tuple\n- del\n')
            entry['instrument/positioners/del/value'] = angles
            data['del'] = angles
            data['image'].attrs['signal_type'] = 'detector'
    with open_nexus_image_stack(path) as stack:
        assert stack.shape == images.shape  # Actual frames, not header nimages.
    selected = (4, 0, 2)  # Deliberate reordered subset of a larger container.
    refs = tuple((path, i) for i in selected)
    points = tuple(('scan-8', i) for i in selected)
    kwargs = dict(mask=mask, saturation=200000, frame_ids=refs, point_ids=points)
    raw = run(angles[list(selected)], refs, **kwargs)
    masked = run(angles[list(selected)],
        (read_image(p, frame=i, mask=mask, exact_frame=True) for p, i in refs), **kwargs)
    with ContainerCursor(path) as cursor:
        motor = cursor.metadata_provider().motors()['del'] if layout == 'bluesky' else angles
        assert len(motor) == cursor.frame_count
        streamed = run(motor[list(selected)],
            (cursor.read_frame(i) for i in selected), **kwargs)
    for result in (raw, masked, streamed):
        assert result.used.all()
        assert result.frame_ids == refs and result.point_ids == points
        np.testing.assert_array_equal(result.angles_deg, angles[list(selected)])
        np.testing.assert_allclose(result.centres_px, raw.centres_px, atol=1e-6, rtol=0)
        assert result.distance_mm == pytest.approx(80., rel=1e-4)
    if layout == 'bluesky':
        automatic = calibrate_direct_beam_scan(path, detector='Detector', detector_config=config(),
            beam_pixel=(80, 22), angle_zero_deg=7., mask=mask, saturation=200000)
        assert automatic.used.all()
        np.testing.assert_array_equal(automatic.angles_deg, angles)


@pytest.fixture
def direct_beam_sources(tmp_path):
    import h5py
    angles = np.array([8., 7.5, 7., 6.5, 6.])
    images = (np.asarray(beam_images(angles)[0]) * 25).astype('uint32')
    images[:, 22, 12] = np.iinfo('uint32').max
    mask = np.zeros(images.shape[1:], bool)
    mask[22, 12] = True
    spec = tmp_path / 'beam.spec'
    spec.write_text('#F beam\n#O0 eta\n\n#S 8 ascan del 8 6 4 1\n#P0 0\n#N 1\n#L del\n'
                    + '\n'.join(str(a) for a in angles) + '\n')
    nexus = tmp_path / 'beam.nxs'
    with h5py.File(nexus, 'w') as f:
        f.create_group('entry').attrs['NX_class'] = 'NXentry'
        f['entry/data/del'] = angles
        f['entry/data/image'] = images
    master = tmp_path / 'beam_master.h5'
    with h5py.File(master, 'w') as f:
        f.create_group('entry').attrs['NX_class'] = 'NXentry'
        f['entry/data/data_000001'] = h5py.ExternalLink(nexus.name, '/entry/data/image')
        f['entry/instrument/detector/detectorSpecific/nimages'] = 1
    options = dict(detector='Detector', detector_config=config(),
                   beam_pixel=(71, 22), angle_zero_deg=7., mask=mask, saturation=200000)
    return spec, nexus, master, angles, options


@pytest.mark.parametrize('kind', ['spec_eiger', 'nexus', 'explicit_eiger'])
def test_single_scan_wrapper_loads_sources(direct_beam_sources, kind):
    spec, nexus, master, angles, options = direct_beam_sources
    if kind == 'spec_eiger':
        result = calibrate_direct_beam_scan(spec, '8.1', image_file=master, **options)
        assert result.point_ids == tuple(('8.1', i) for i in range(5))
    elif kind == 'nexus':
        result = calibrate_direct_beam_scan(nexus, **options)
    else:
        result = calibrate_direct_beam_scan(master, angles_deg=angles, **options)
    path = nexus if kind == 'nexus' else master
    assert result.frame_ids == tuple((path, i) for i in range(5))
    np.testing.assert_array_equal(result.angles_deg, angles)
    assert result.used.all()
    assert result.distance_mm == pytest.approx(80., rel=1e-4)
    assert result.intercept_px == pytest.approx(80., abs=.001)  # Free, not beam x=71.


def test_source_loader_is_lazy_closes_and_preserves_subset(direct_beam_sources):
    import h5py
    from xrd_tools.integrate import open_direct_beam_scan
    spec, nexus, master, angles, options = direct_beam_sources
    before = h5py.h5f.get_obj_count()
    with open_direct_beam_scan(spec, '8.1', image_file=master,
                               frame_indices=(4, 0, 2)) as inputs:
        frames = list(inputs.images)
        assert all(frame.image is None for frame in frames)
        np.testing.assert_array_equal(inputs.angles_deg, angles[[4, 0, 2]])
        assert inputs.frame_ids == tuple((master, i) for i in (4, 0, 2))
        assert inputs.point_ids == tuple(('8.1', i) for i in (4, 0, 2))
        result = calibrate_direct_beam(inputs.angles_deg, frames,
            frame_ids=inputs.frame_ids, point_ids=inputs.point_ids, **options)
        assert result.used.all()
    assert h5py.h5f.get_obj_count() == before
    with pytest.raises(ValueError):
        calibrate_direct_beam_scan(nexus, **{**options, 'beam_pixel': (-1, -1)})
    assert h5py.h5f.get_obj_count() == before


def test_source_wrapper_count_mismatch_and_explicit_subset(direct_beam_sources):
    import h5py
    spec, nexus, master, angles, options = direct_beam_sources
    with h5py.File(nexus, 'r+') as f:
        del f['entry/data/del']
        f['entry/data/del'] = angles[:4]
    with pytest.raises(ValueError, match='count'):
        calibrate_direct_beam_scan(nexus, **options)
    result = calibrate_direct_beam_scan(nexus, frame_indices=(3, 0, 2), **options)
    np.testing.assert_array_equal(result.angles_deg, angles[[3, 0, 2]])
    assert result.frame_ids == tuple((nexus, i) for i in (3, 0, 2))
    with pytest.raises(ValueError, match='angle'):
        calibrate_direct_beam_scan(nexus, frame_indices=(0, 2, 4), **options)


def test_source_wrapper_rejects_missing_motor_and_conflicting_inputs(direct_beam_sources):
    spec, nexus, master, angles, options = direct_beam_sources
    with pytest.raises(ValueError, match='del'):
        calibrate_direct_beam_scan(master, **options)
    with pytest.raises(ValueError, match='eta'):
        calibrate_direct_beam_scan(spec, 8, motor='eta', image_file=master, **options)
    with pytest.raises(ValueError, match='either|only one'):
        calibrate_direct_beam_scan(spec, 8, images=(), image_file=master, **options)


def test_frame_source_labels_metadata_and_read_rejections(tmp_path):
    import tifffile
    from xrd_tools.core.scan import ScanFrame
    from xrd_tools.sources import MemoryFrameSource
    angles = [8., 7.5, 7., 6.5, 6.]
    labels = (10, 20, 30, 40, 50)
    frames = []
    for label, angle, image in zip(labels, angles, beam_images(angles)[0]):
        path = tmp_path / f'{label}.tif'
        if label != 30:
            tifffile.imwrite(path, image.astype('float32'))
        frames.append(ScanFrame(index=label, source_path=path, metadata={'del': angle}))
    source = MemoryFrameSource(frames, name='run-uid')
    result = calibrate_direct_beam_scan(source, detector='Detector', detector_config=config(),
                                       beam_pixel=(80, 22), angle_zero_deg=7.)
    assert result.frame_ids == tuple(('run-uid', label) for label in labels)
    assert result.point_ids == result.frame_ids
    np.testing.assert_array_equal(result.angles_deg, angles)
    np.testing.assert_array_equal(result.used, [1, 1, 0, 1, 1])
    assert 'FileNotFoundError' in result.rejection_reasons[2]
    assert source.load_frame(10).shape == (45, 161)  # Caller still owns its source.


def test_caller_source_explicit_angles_and_original_labels():
    from xrd_tools.core.scan import ScanFrame
    from xrd_tools.sources import MemoryFrameSource
    angles = np.array([8., 7.5, 7., 6.5, 6.])
    labels = (10, 20, 30, 40, 50)
    source = MemoryFrameSource([ScanFrame(index=i, image=image)
        for i, image in zip(labels, beam_images(angles)[0])], name='remote-run-uid')
    result = calibrate_direct_beam_scan(source, angles_deg=angles, frame_indices=(50, 10, 30),
        detector='Detector', detector_config=config(), beam_pixel=(80, 22), angle_zero_deg=7.)
    np.testing.assert_array_equal(result.angles_deg, angles[[4, 0, 2]])
    assert result.frame_ids == tuple(('remote-run-uid', i) for i in (50, 10, 30))
    assert result.used.all()


def test_caller_cursor_remains_open_and_nondefault_entry(direct_beam_sources):
    import h5py
    from xrd_tools.sources import ContainerCursor, NexusStackSource
    _, nexus, master, angles, options = direct_beam_sources
    with ContainerCursor(master) as cursor:
        source = NexusStackSource(master, cursor=cursor)
        result = calibrate_direct_beam_scan(source, angles_deg=angles, **options)
        assert result.used.all()
        assert cursor.read_frame(0).dtype == np.dtype('uint32')
    with h5py.File(nexus, 'r+') as f:
        f.move('entry', 'measurement')
    result = calibrate_direct_beam_scan(nexus, entry='measurement', **options)
    assert result.used.all()
    np.testing.assert_array_equal(result.angles_deg, angles)


def test_nexus_angle_read_does_not_materialize_images(direct_beam_sources, monkeypatch):
    import h5py
    from xrd_tools.io.nexus import read_nexus
    _, nexus, _, angles, _ = direct_beam_sources
    reads = []
    original = h5py.Dataset.__array__
    def observed_read(dataset, *args, **kwargs):
        reads.append(dataset.name)
        return original(dataset, *args, **kwargs)  # Spy only; actual HDF5 reads.
    monkeypatch.setattr(h5py.Dataset, '__array__', observed_read)
    result = read_nexus(nexus, motor_names=['del'], counter_names=[])
    np.testing.assert_array_equal(result.angles['del'], angles)
    assert '/entry/data/image' not in reads


def test_import_is_lazy_and_headless():
    child = subprocess.run([sys.executable,'-c',
        'import sys; from xrd_tools.integrate import calibrate_direct_beam; '
        'assert not any(m.startswith(("pyFAI", "PyQt", "PySide", "xrayutilities")) for m in sys.modules)'],
        capture_output=True,text=True)
    assert child.returncode == 0,child.stderr


def test_registered_binning_and_unsigned_dummy():
    angles = np.array([1.,.5,0.,-.5,-1.])
    shape=(65,487)
    images,_,beam=beam_images(angles,shape=shape,pitches=(516e-6,172e-6),distance=.5,zero=0)
    images=[im.astype('uint32') for im in images]
    images[2][32,243]=np.iinfo('uint32').max-1  # Pilatus -2, cast by acquisition
    result=calibrate_direct_beam(angles,images,detector='Pilatus100k',
        beam_pixel=beam,angle_zero_deg=0)
    assert result.image_shape == shape
    assert result.pixel_pitch_m == pytest.approx(172e-6)
    assert result.distance_m == pytest.approx(.5,rel=1e-4)
    assert not result.used[2]


@pytest.mark.parametrize('mask_matches_image', [False, True])
def test_registered_binning_preserves_configured_mask(mask_matches_image):
    from pyFAI.detectors import detector_factory
    angles = np.array([1., .5, 0., -.5, -1.])
    shape = (65, 487)
    images, _, beam = beam_images(angles, shape=shape,
        pitches=(516e-6, 172e-6), distance=.5, zero=0.)
    detector = detector_factory('Pilatus100k')
    if mask_matches_image:
        assert detector.guess_binning(shape)
    mask = np.zeros(shape if mask_matches_image else detector.shape, np.int8)
    mask[:, 243] = 1
    detector.mask = mask

    if mask_matches_image:
        result = calibrate_direct_beam(angles, images, detector=detector,
            beam_pixel=beam, angle_zero_deg=0.)
        np.testing.assert_array_equal(result.used, [True, True, False, True, True])
        assert 'masked/gap' in result.rejection_reasons[2]
        assert result.distance_m == pytest.approx(.5, rel=2e-5)
    else:
        with pytest.raises(ValueError, match='detector mask shape differs'):
            calibrate_direct_beam(angles, images, detector=detector,
                beam_pixel=beam, angle_zero_deg=0.)

    assert detector.shape == (shape if mask_matches_image else (195, 487))
    assert detector.binning == ((3, 1) if mask_matches_image else (1, 1))
    np.testing.assert_array_equal(detector.mask, mask)


def test_wide_scan_and_positive_statistical_uncertainty():
    angles=np.array([12.,16.,22.,23.,28.,34.,37.])
    images,centres,beam=beam_images(angles,shape=(41,481),distance=.04,zero=23.)
    rng=np.random.default_rng(328)
    for im in images: im += rng.normal(0,.3,im.shape)
    result=calibrate_direct_beam(angles,images,detector='Detector',
        detector_config=config((41,481)),beam_pixel=(beam[0]+15,beam[1]+1),angle_zero_deg=23.)
    assert result.distance_m == pytest.approx(.04,rel=2e-5)
    assert 0 < result.distance_std_m < 1e-6
    np.testing.assert_allclose(result.centres_px,centres,atol=.001)


def test_custom_corners_not_hidden_by_detector_clone():
    from pyFAI.detectors import Detector
    det=Detector(pixel1=120e-6,pixel2=80e-6,max_shape=(45,161))
    det.set_pixel_corners(det.get_pixel_corners().copy())
    with pytest.raises(ValueError,match='uniform, flat'):
        calibrate_direct_beam([0,1,2],[],detector=det,beam_pixel=(80,22),angle_zero_deg=0)


def test_constant_peak_is_degenerate_and_extra_frame_is_error():
    angles=[6,7,8]
    images,_,_=beam_images([7,7,7])
    with pytest.raises(ValueError,match='degenerate'):
        run(angles,images)
    with pytest.raises(ValueError,match='length'):
        run(angles,images+images)


def test_streaming_does_not_retain_input_frames():
    import weakref
    angles=[8.,7.5,7.,6.5,6.]
    previous=[]
    def stream():
        for angle in angles:
            assert not previous or previous[-1]() is None
            image=beam_images([angle])[0][0]
            previous.append(weakref.ref(image))
            yield image
            del image
    ids = tuple(('run-uid', event) for event in (18, 3, 25, 4, 6))
    result=run(angles,stream(),frame_ids=ids,point_ids=ids)
    assert result.used.all()
    assert result.frame_ids == result.point_ids == ids
    assert all(ref() is None for ref in previous)


def test_find_beam_spot_ignores_a_hot_pixel_and_a_gap():
    """The automatic beam pixel (maintainer, 2026-09-29): the brightest 5×5 sum, refined as a
    centroid; a lone hot pixel brighter than the beam's peak and a module gap do not attract it."""
    from xrd_tools.integrate.direct_beam import find_beam_spot
    yy, xx = np.indices((45, 161))
    image = 12 + .015*xx + 4000*np.exp(-.5*(((xx-80.3)/1.6)**2+((yy-22.6)/1.6)**2))
    image[5, 150] = 30000.  # hotter than the beam's peak, alone
    gap = np.zeros(image.shape, bool)
    gap[:, 60:64] = True  # a module gap crossing the beam's row
    image[gap] = -1
    assert find_beam_spot(image, gap) == pytest.approx((80.3, 22.6), abs=.05)
    with pytest.raises(ValueError, match='no direct-beam spot stands clear'):
        find_beam_spot(12 + .015*xx)


#: 17-2's turned Pilatus 100K (oriented 487 rows × 195 columns, 172 µm) about 995 mm out, del −1…1°.
PILATUS_17_2 = dict(shape=(487, 195), pitches=(172e-6, 172e-6), distance=.995, zero=0., motion='vertical')


def stuck_pixel_scan(*, beam=True, stray=.01, seed=20261203):
    """17-2's attenuated direct-beam scan (maintainer, 2026-12-03): a beam about one row tall whose whole
    5×5 sum is a tenth of one stuck pixel's reading (945681, once 900700), over sparse stray counts."""
    angles = np.linspace(-1., 1., 51)
    images, expected, origin = beam_images(angles, widths=(1.2, .5), peak=25000., background=False,
                                           **PILATUS_17_2)
    rng = np.random.default_rng(seed)
    for index, image in enumerate(images):
        if not beam:
            image[:] = 0.
        image += rng.poisson(stray, image.shape)
        image[44, 23] = 900700. if index == 28 else 945681.
    return angles, images, expected, origin


def test_find_beam_spot_is_not_carried_by_one_pixel():
    """The scan's hot pixels (HOT-PIXEL-MASK-1229's owner) are the stuck pixel alone; without it the spot is the
    beam. Supersedes the held per-frame row: one frame cannot tell a stuck pixel from a narrow beam (Codex event 1)."""
    from xrd_tools.corrections.hot_pixels import hot_pixel_mask
    from xrd_tools.integrate.direct_beam import find_beam_spot
    _, images, expected, origin = stuck_pixel_scan()
    hot = hot_pixel_mask(images)
    assert np.argwhere(hot).tolist() == [[44, 23]]
    assert images[25].sum() - 945681. < 945681. / 8
    assert find_beam_spot(images[25], hot) == pytest.approx((origin[0], expected[25]), abs=.05)


def test_a_stuck_pixel_brighter_than_an_attenuated_scan_is_not_its_beam():
    """The stuck pixel at both ends and at the zero made the motion check call the scan motionless, and
    would have put the fit's strip through it."""
    from xrd_tools.integrate.direct_beam import infer_direct_beam_motion
    angles, images, expected, origin = stuck_pixel_scan()
    shape, pitches = PILATUS_17_2['shape'], PILATUS_17_2['pitches']
    options = dict(detector='Detector', detector_config=config(shape, pitches))
    motion, delta, ends = infer_direct_beam_motion(images, return_details=True, **options)
    assert (motion, ends) == ('vertical', (0, 50))
    assert delta == pytest.approx((0., expected[-1] - expected[0]), abs=.05)
    found = calibrate_direct_beam(angles, iter(images), motion='vertical', angle_zero_deg=0., **options)
    assert found.beam_pixel == pytest.approx((origin[0], expected[25]), abs=.05)
    assert found.used.all() and found.distance_m == pytest.approx(.995, rel=1e-4)
    assert found.hot_pixels == ((44, 23),)  # the masked pixel is recorded as oriented [row, column], Stitch's order
    with pytest.raises(ValueError, match='Ambiguous'):  # with the owner off, v1.2.27's reading of the scan
        infer_direct_beam_motion(images, hot_pixel_cutoff=None, **options)


@pytest.mark.parametrize('stray', [.01, .3, 3.])
@pytest.mark.parametrize('seed', range(4))
def test_a_scan_without_a_beam_is_still_refused_beside_a_stuck_pixel(stray, seed):
    """No false readiness once the stuck pixel stops answering: the same scan without its beam refuses."""
    from xrd_tools.integrate.direct_beam import infer_direct_beam_motion
    _, images, _, _ = stuck_pixel_scan(beam=False, stray=stray, seed=seed)
    with pytest.raises(ValueError, match='No usable|Ambiguous'):
        infer_direct_beam_motion(images, detector='Detector',
                                 detector_config=config(PILATUS_17_2['shape'], PILATUS_17_2['pitches']))


@pytest.mark.parametrize('case', ['narrow', 'integrating_offset'])
@pytest.mark.parametrize('consumer', ['motion', 'fit'])
def test_automatic_direct_beam_preserves_a_valid_gaussian(case, consumer):
    from xrd_tools.integrate.direct_beam import infer_direct_beam_motion

    pitches = (172e-6, 172e-6)
    distance = .2
    angles = np.rad2deg(np.arctan(np.arange(-10, 11, 5) * pitches[1] / distance))
    widths, peak, offset = ((.32, .32), 150., 0.) if case == 'narrow' else ((.9, .9), 15., 4.)
    images, expected, origin = beam_images(angles, pitches=pitches, distance=distance, zero=0.,
                                          widths=widths, peak=peak, background=False)
    images = [image + offset for image in images]
    options = dict(detector='Detector', detector_config=config(pitches=pitches))
    given = calibrate_direct_beam(angles, images, beam_pixel=origin, angle_zero_deg=0., **options)
    assert given.used.all() and given.distance_m == pytest.approx(distance, rel=1e-4)
    if consumer == 'motion':
        motion, delta, endpoints = infer_direct_beam_motion(images, return_details=True, **options)
        assert (motion, endpoints) == ('horizontal', (0, 4))
        assert delta == pytest.approx((expected[-1] - expected[0], 0.), abs=.05)
    else:
        automatic = calibrate_direct_beam(angles, images, angle_zero_deg=0., **options)
        assert automatic.used.all() and automatic.distance_m == pytest.approx(distance, rel=1e-4)


@pytest.mark.parametrize('stuck', [False, True])
def test_motion_uses_available_frames_when_interior_images_are_missing(stuck):
    from xrd_tools.integrate.direct_beam import infer_direct_beam_motion

    angles = np.linspace(6.25, 7.75, 9)
    images, centres, _ = beam_images(angles)
    for image in images:
        if stuck:
            image[4, 10] = 950000.
    for index in (1, 2, 3, 5, 6, 7):
        images[index] = None
    motion, displacement, endpoints = infer_direct_beam_motion(
        images, detector='Detector', detector_config=config(), return_details=True)
    assert (motion, endpoints) == ('horizontal', (0, 8))
    assert displacement == pytest.approx((centres[-1] - centres[0], 0.), abs=.05)


def test_distance_cancellation_checks_the_lazy_frame_passes():
    from threading import Event

    from xrd_tools.core.scan import ScanFrame

    angles = np.linspace(6.25, 7.75, 5)
    images, _, _ = beam_images(angles)
    cancelled = Event()
    reads = []

    def load(frame):
        reads.append(frame.index)
        cancelled.set()
        return images[frame.index]

    frames = [ScanFrame(index=index, loader=load) for index in range(len(angles))]
    with pytest.raises(InterruptedError, match='cancelled'):
        run(angles, frames, cancelled=cancelled)
    assert reads == [0]


@pytest.mark.parametrize('hot', [(243, 101), (44, 97)], ids=['centroid', 'strip'])
def test_automatic_direct_beam_with_a_nearby_stuck_pixel(hot):
    from xrd_tools.integrate.direct_beam import find_beam_spot

    angles, images, expected, origin = stuck_pixel_scan()
    for image in images:
        image[hot], image[44, 23] = image[44, 23], image[hot]
    options = dict(detector='Detector', detector_config=config(PILATUS_17_2['shape'],
                                                              PILATUS_17_2['pitches']))
    beam = None
    if hot[1] == origin[0]:
        beam = origin  # isolate the fit strip from the automatic spot finder
    else:  # the scan's hot pixels, not one frame, set the defect aside (supersedes Codex's unmasked assertion)
        from xrd_tools.corrections.hot_pixels import hot_pixel_mask
        masked = hot_pixel_mask(images)
        assert np.argwhere(masked).tolist() == [list(hot)]
        assert find_beam_spot(images[25], masked) == pytest.approx((origin[0], expected[25]), abs=.05)
    found = calibrate_direct_beam(angles, images, beam_pixel=beam, motion='vertical', angle_zero_deg=0., **options)
    assert found.beam_pixel == pytest.approx((origin[0], expected[25]), abs=.05)
    assert found.used.all() and found.distance_m == pytest.approx(.995, rel=1e-4)


def test_the_beam_pixel_is_found_on_the_frame_nearest_the_zero():
    angles = np.array([8.1, 7.7, 7.13, 7., 6.82, 6.2, 5.7])
    images, expected, beam = beam_images(angles)
    images[3] = None  # the zero frame is missing: the next nearest, 7.13°, shows the beam
    found = calibrate_direct_beam(angles, iter(images), detector='Detector', detector_config=config(),
                                  angle_zero_deg=7.)
    assert found.beam_pixel == pytest.approx((expected[2], beam[1]), abs=.05)
    given = run(angles, iter(images), beam=beam)  # the same strips as a typed beam pixel
    assert given.beam_pixel == beam and found.distance_m == given.distance_m
    flat = [np.full((45, 161), 12.) for _ in angles]
    with pytest.raises(ValueError, match='no frame shows the direct beam; enter the beam pixel'):
        calibrate_direct_beam(angles, iter(flat), detector='Detector', detector_config=config(), angle_zero_deg=7.)


def test_the_beam_spot_is_found_on_the_real_17_2_direct_beam_scan():
    """17-2's direct-beam scan 3 (nu −5…5°, Pilatus 300K-W .raw, headerless): the spot found at the
    zero is the beamline's recorded direct-beam pixel (its ROIs centre on 279, 97), and the fit equals
    the one from that pixel typed in."""
    import os
    from xrd_tools.integrate.direct_beam import calibrate_direct_beam_scan
    configured = os.environ.get("XDART_TEST_DATA")
    if not configured:
        pytest.skip("XDART_TEST_DATA is not configured")
    root = Path(configured) / "stitching" / "data" / "direct_beam"
    if not (root / "direct_beam").is_file():
        pytest.skip("XDART_TEST_DATA lacks stitching/data/direct_beam")
    common = dict(scan="3", motor="nu", image_dir=root, filename_template="b_thampy_direct_beam_scan{scan}_{point:04d}.raw",
                  reader_options={"detector_shape": (195, 1475), "raw_dtype": "int32", "raw_header_skip": 0},
                  detector="Pilatus300kw", motion="horizontal", angle_zero_deg=0.)
    found = calibrate_direct_beam_scan(root / "direct_beam", beam_pixel=None, **common)
    typed = calibrate_direct_beam_scan(root / "direct_beam", beam_pixel=(279., 97.), **common)
    assert found.beam_pixel == pytest.approx((279., 97.), abs=.5)
    assert found.used.all() and found.distance_m == typed.distance_m


@pytest.mark.parametrize('motion,shape,pitches,true_zero', [
    ('horizontal', (45, 161), (120e-6, 80e-6), (70., 22.)),
    ('vertical', (171, 39), (55e-6, 130e-6), (19., 80.)),
])
def test_the_zero_angle_beam_pixel_is_the_fits_intercept_not_the_strip_locator(motion, shape, pitches, true_zero):
    """Codex review F1: with no frame at the zero, the spot found on the nearest frame only places
    the strips; the zero-angle beam is the fitted centre along the motion, the strip across it."""
    angles = np.array([6.6, 6.8, 7.2, 7.4])  # the zero is 7°, and no frame is at it
    images, _expected, origin = beam_images(angles, shape=shape, pitches=pitches, motion=motion,
                                            centre=true_zero)
    result = calibrate_direct_beam(angles, images, detector='Detector', detector_config=config(shape, pitches),
                                   beam_pixel=None, angle_zero_deg=7., motion=motion)
    axis = 0 if motion == 'horizontal' else 1
    assert abs(result.beam_pixel[axis] - origin[axis]) > 1  # the nearest frame is not at the zero
    assert result.zero_beam_pixel == pytest.approx(origin, abs=.05)
    linear = calibrate_direct_beam(angles, images, detector='Detector', detector_config=config(shape, pitches),
                                   beam_pixel=None, angle_zero_deg=7., motion=motion, model='linear')
    assert linear.zero_beam_pixel == pytest.approx(origin, abs=.2)


def _grouped_beam_source(tmp_path, operation, *, damage=None, image_index=2):
    from xrd_tools.core.scan import SourceKind, SourceSpec
    from xrd_tools.sources.point_images import PointImagePolicy
    from xrd_tools.sources.registry import open_source

    angles = np.array([8., 7.5, 7., 6.5, 6.])
    if damage == 'weak_signed':
        angles = 7. + np.rad2deg(np.arctan(np.arange(20, -21, -10) / 1000.))
        images, centres, beam = beam_images(angles, widths=(.62, .62), peak=4.9, background=False)
    else:
        images, centres, beam = beam_images(angles)
    raw = []
    for image in images:
        first = image.astype(np.uint16)
        second = (2 * image).astype(np.uint16)
        if damage in {'signed', 'weak_signed'}:
            first = np.full(image.shape, 1200, dtype=np.uint16)
            second = (1200 + image - (50 if damage == 'signed' else 0)).astype(np.uint16)
            if damage == 'weak_signed':
                second[0] -= 1
        raw.extend((first, second))
    if damage in {'cutoff', 'dtype', 'unused'}:
        raw[2][22, 20] = np.iinfo(np.uint16).max if damage == 'dtype' else 9000
    path = tmp_path / 'beam'
    path.write_text('#F beam\n#O0 del\n\n#S 1 ascan del 8 6 4 1\n#P0 7\n#N 1\n#L del\n'
                    + '\n'.join(str(angle) for angle in angles) + '\n')
    for index, image in enumerate(raw):
        image.tofile(tmp_path / f'beam_scan1_{index:04}.raw')
    policy = PointImagePolicy(2, operation, image_index=image_index)
    source = open_source(SourceSpec(path, SourceKind.SPEC, options={
        'scan': '1.1', 'image_dir': str(tmp_path), 'require_complete_images': True,
        'point_images': policy.to_dict(),
        'read_image_kwargs': {'detector_shape': (45, 161), 'raw_dtype': 'uint16'}}))
    options = dict(detector='Detector', detector_config=config(), beam_pixel=beam, angle_zero_deg=7.)
    return source, angles, centres, options


@pytest.mark.parametrize('damage,saturation', [('cutoff', 9000), ('dtype', None)])
def test_grouped_direct_beam_rejects_native_saturation_hidden_by_average(tmp_path, damage, saturation):
    source, angles, centres, options = _grouped_beam_source(tmp_path, 'average', damage=damage)
    try:
        result = calibrate_direct_beam_scan(source, saturation=saturation, **options)
        np.testing.assert_array_equal(result.used, [True, False, True, True, True])
        assert 'saturated pixels in beam strip/ROI' in result.rejection_reasons[1]
        assert result.distance_m == pytest.approx(.08, rel=2e-4)
        np.testing.assert_array_equal(result.angles_deg, angles)
        np.testing.assert_allclose(result.centres_px[result.used], centres[result.used], atol=.002)
    finally:
        getattr(source, 'close', lambda: None)()


@pytest.mark.parametrize('operation', ['average', 'select', 'difference'])
def test_grouped_direct_beam_clean_points_preserve_gaussian_fit(tmp_path, operation):
    source, angles, centres, options = _grouped_beam_source(tmp_path, operation)
    try:
        result = calibrate_direct_beam_scan(source, **options)
        assert result.used.all()
        assert result.distance_m == pytest.approx(.08, rel=2e-4)
        np.testing.assert_allclose(result.centres_px, centres, atol=.002)
        np.testing.assert_array_equal(result.angles_deg, angles)
        assert result.point_ids == tuple((source.path, label) for label in source.frame_indices)
    finally:
        getattr(source, 'close', lambda: None)()


def test_grouped_direct_beam_select_ignores_unused_native_saturation(tmp_path):
    source, _angles, centres, options = _grouped_beam_source(tmp_path, 'select', damage='unused')
    try:
        result = calibrate_direct_beam_scan(source, saturation=9000, **options)
        assert result.used.all()
        np.testing.assert_allclose(result.centres_px, centres, atol=.002)
    finally:
        getattr(source, 'close', lambda: None)()


@pytest.mark.parametrize('exclusion', ['mask', 'roi', 'strip'])
def test_grouped_direct_beam_native_saturation_respects_static_strip_and_roi(tmp_path, exclusion):
    source, _angles, centres, options = _grouped_beam_source(tmp_path, 'average', damage='cutoff')
    if exclusion == 'mask':
        mask = np.zeros((45, 161), dtype=bool)
        mask[22, 20] = True
        options['mask'] = mask
    elif exclusion == 'roi':
        options['roi'] = (45, 19, 116, 26)
    else:
        # The same used native value, outside the fitted horizontal strip.
        raw_path = tmp_path / 'beam_scan1_0002.raw'
        image = np.fromfile(raw_path, dtype=np.uint16).reshape(45, 161)
        image[22, 20], image[5, 20] = image[5, 20], image[22, 20]
        image.tofile(raw_path)
    try:
        result = calibrate_direct_beam_scan(source, saturation=9000, **options)
        assert result.used.all()
        np.testing.assert_allclose(result.centres_px, centres, atol=.002)
    finally:
        getattr(source, 'close', lambda: None)()


def test_grouped_direct_beam_difference_keeps_signed_background_and_positive_peak(tmp_path):
    source, _angles, centres, options = _grouped_beam_source(tmp_path, 'difference', damage='signed')
    try:
        assert (source.load_frame(0) < 0).any()
        result = calibrate_direct_beam_scan(source, **options)
        assert result.used.all()
        assert result.distance_m == pytest.approx(.08, rel=2e-4)
        np.testing.assert_allclose(result.centres_px, centres, atol=.002)
    finally:
        getattr(source, 'close', lambda: None)()


def test_grouped_direct_beam_difference_preserves_a_weak_automatic_spot(tmp_path):
    from xrd_tools.integrate.direct_beam import infer_direct_beam_motion, open_direct_beam_scan

    source, _angles, centres, options = _grouped_beam_source(tmp_path, 'difference', damage='weak_signed')
    try:
        assert (source.load_frame(0) < 0).any()
        fitted = calibrate_direct_beam_scan(source, **options)
        assert fitted.used.all() and fitted.distance_m == pytest.approx(.08, rel=1e-4)
        options.pop('beam_pixel')
        options.pop('angle_zero_deg')
        with open_direct_beam_scan(source) as scan:
            motion, delta, ends = infer_direct_beam_motion(list(scan.images), return_details=True, **options)
        assert (motion, ends) == ('horizontal', (0, 4))
        assert delta == pytest.approx((centres[-1] - centres[0], 0.), abs=.05)
    finally:
        getattr(source, 'close', lambda: None)()


def test_grouped_direct_beam_motion_skips_native_saturated_endpoint(tmp_path):
    from xrd_tools.integrate.direct_beam import infer_direct_beam_motion, open_direct_beam_scan

    source, _angles, _centres, options = _grouped_beam_source(tmp_path, 'average', damage='cutoff')
    try:
        with open_direct_beam_scan(source, frame_indices=(1, 2, 3, 4)) as scan:
            images = list(scan.images)
            motion, displacement, endpoints = infer_direct_beam_motion(images,
                detector=options['detector'], detector_config=options['detector_config'],
                saturation=9000, return_details=True)
        assert motion == 'horizontal'
        assert displacement[0] > 0
        assert endpoints == (1, 3)
    finally:
        getattr(source, 'close', lambda: None)()
