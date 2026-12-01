from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from tests.core.test_operation_replay import _grouped_stitch_form
from tests.core.test_stitch_operation import _native_form
from xrd_tools.analysis.module_transaction import ModuleDisposition
from xrd_tools.analysis.stitch_operation import read_stitch_contributor_view, run_stitch_operation
from xrd_tools.analysis.stitch_values import prepare_stitch_tool
from xrd_tools.integrate.stitch_conditioning import StitchConditioning
from xrd_tools.io.analysis_artifact import AnalysisArtifactInvalid, inspect_analysis_artifact
from xrd_tools.io.frame_view import read_contributing_frame_view


@pytest.mark.parametrize("grouped", (False, True), ids=("single-raw", "average-two-raw"))
def test_stitch_contributor_reads_saved_mirrored_pixels(tmp_path, grouped):
    form = (
        _grouped_stitch_form(tmp_path, "multigeometry", "average")
        if grouped else _native_form(tmp_path, "multigeometry", scans="1")
    )
    pixels = np.full(form.detector_shape, 10, dtype=np.int32)
    pixels[7, 19] = 52
    pixels[63, 112] = 86
    for index, path in enumerate(sorted(Path(form.image_dir).glob("sample_scan1_*.raw"))):
        (pixels + 4 * index).tofile(path)
    form = replace(form, mode="2d", output_path=Path(form.output_path).with_name("sample_stitch2d.nexus"),
                   conditioning=StitchConditioning("off"), image_rotation=180, image_flip=True)
    preview = prepare_stitch_tool(form)
    assert preview.requests, preview
    result = run_stitch_operation(preview.requests[0])
    assert result.terminal.disposition is ModuleDisposition.COMMITTED, result.terminal
    row = result.payload.contributing_frames[0]
    scan = row["key"].split("/")[0][5:]
    operands = row["source_constituents"] if grouped else (row,)
    assert all(operand["source_snapshot"]["flip_horizontal"] is True for operand in operands)

    native = pixels + 2 if grouped else pixels
    rotated = np.rot90(native, 2)
    expected = np.flip(rotated, axis=1)
    assert not np.array_equal(expected, rotated)
    path = result.request.module.output.target
    view = read_contributing_frame_view(path, 0, scan=scan, full_raw=True, artifact_payload=result.payload)
    np.testing.assert_array_equal(view.raw, expected)
    reduced = read_stitch_contributor_view(result.payload, 0, scan=scan)
    np.testing.assert_array_equal(reduced.raw, expected)

    with h5py.File(path, "r+") as artifact:
        source = artifact[f"entry/stitch/frames/{row['key']}/source"]
        if grouped:
            source = source["constituents/0000"]
        source.attrs["flip_horizontal"] = np.uint8(1)
    with pytest.raises(AnalysisArtifactInvalid, match="contributing frame numeric attribute exceeds its bound"):
        inspect_analysis_artifact(path)
