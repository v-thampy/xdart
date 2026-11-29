"""GI-CORRECTIONS-1222 2b-3, I14: a corrected result's metadata table carries its per-frame GI facts.

The processed metadata projection (the table the Metadata window and its detached Scan Plot show) gains reserved GI
columns, units in the name, read from the verified label-indexed record and joined by frame label; a fact that does
not apply is missing, never zero. The columns are display only: no frame's metadata gains them, so no operation reads
them back or writes them into another result. No new HDF5 reading path: the table's own processed-source read and its
revision fence.
"""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from tests.core.test_gi_record import THETAS, _plan, _scan, _spec, _write

GI_NAMES = ("GI θ (deg)", "GI incidence (deg)", "GI energy (eV)", "GI film αc (deg)", "GI depth 1/e (nm)",
            "GI footprint", "GI pixels below horizon")


def _table(path):
    from xrd_tools.analysis.scan_operations import AnalysisDisposition, MetadataTablePlan, run_metadata_table
    from xrd_tools.core.scan import SourceKind, SourceSpec
    table = run_metadata_table(MetadataTablePlan(SourceSpec(path, SourceKind.PROCESSED_NEXUS)))
    assert table.disposition is AnalysisDisposition.COMPLETED, (table.code, table.diagnostics)
    return table


def _record(path):
    from xrd_tools.io.gi_record import read_gi_record
    with h5py.File(path, "r") as handle:
        return read_gi_record(handle["entry"])


def _column(table, name):
    (column,) = [column for column in table.columns if column.name == name]
    return column


def test_i14_a_corrected_result_s_table_carries_its_gi_facts_by_label(tmp_path):
    """F: every GI column, for every row, is the record's value for that row's label (depth in nm); the Scan Plot's
    columns hold depth against θ on the same labels."""
    from xrd_tools.analysis.scan_operations import metadata_plot_columns
    path = tmp_path / "corrected.nexus"
    assert not _write(path, _plan(_spec())).failed
    table, record = _table(path), _record(path)
    assert tuple(column.name for column in table.columns[-len(GI_NAMES):]) == GI_NAMES
    for name, key, scale in (("GI θ (deg)", "theta", 1.0), ("GI incidence (deg)", "incidence", 1.0),
                             ("GI energy (eV)", "energy", 1.0), ("GI film αc (deg)", "film_critical_angle", 1.0),
                             ("GI depth 1/e (nm)", "depth_1e", 1e9), ("GI footprint", "footprint", 1.0),
                             ("GI pixels below horizon", "below_horizon", 1.0)):
        column = _column(table, name)
        assert column.kind == "numeric", name
        expected = [record.row(label)[key] * scale for label in table.labels]
        np.testing.assert_allclose(column.numeric, expected, rtol=1e-15, err_msg=name)
    plot = metadata_plot_columns(table)
    np.testing.assert_array_equal(plot["GI θ (deg)"], THETAS)
    assert np.all(np.diff(plot["GI depth 1/e (nm)"]) > 0)  # a larger incidence reaches deeper


def test_i14_the_gi_facts_join_by_label_past_a_dropped_frame(tmp_path):
    """F: with the middle frame's outputs dropped (its record row kept), each row still shows its own label's facts:
    a positional join would shift them."""
    from xrd_tools.core.strictness import StrictPolicy
    scan = _scan()
    scan.frames[1].image = np.full(scan.frames[1].image.shape, np.nan)
    path = tmp_path / "dropped.nexus"
    assert not _write(path, _plan(_spec()), scan, strict=StrictPolicy.graceful()).failed
    table, record = _table(path), _record(path)
    assert record.labels == (0, 1, 2)
    theta = _column(table, "GI θ (deg)").numeric
    assert [float(value) for value in theta] == [THETAS[label] for label in table.labels]


def test_i14_facts_that_do_not_apply_stay_missing(tmp_path):
    """F: a footprint-only spec has no film (no depth, no film critical angle) and evaluates no exit angles: those
    columns are missing, not zero, while the footprint and the angles are shown."""
    from xrd_tools.corrections.grazing import Footprint, GICorrections
    path = tmp_path / "footprint.nexus"
    assert not _write(path, _plan(GICorrections(footprint=Footprint("unbounded")))).failed
    table = _table(path)
    for name in ("GI depth 1/e (nm)", "GI film αc (deg)", "GI pixels below horizon"):
        assert np.all(np.isnan(_column(table, name).numeric)), name
    np.testing.assert_allclose(_column(table, "GI footprint").numeric,
                               [1.0 / np.sin(np.radians(theta)) for theta in THETAS], rtol=1e-12)


def test_i14_an_uncorrected_result_shows_no_gi_columns(tmp_path):
    """P: without a record the table is the parent's: no GI column (the plan is built without the GI correction
    field, so the row runs on the parent too)."""
    from xrd_tools.reduction import GIMode, Integration1DPlan, Integration2DPlan, ReductionPlan
    plan = ReductionPlan(
        integration_1d=Integration1DPlan(npt=40, unit="q_A^-1", radial_range=(0.0, 3.0)),
        integration_2d=Integration2DPlan(npt_rad=30, npt_azim=24, unit="qip_A^-1", radial_range=(-3.0, 3.0),
                                         azimuth_range=(0.0, 3.0)),
        gi=GIMode(incidence_motor="th", mode_1d="q_oop", mode_2d="qip_qoop", method="no"))
    path = tmp_path / "plain.nexus"
    assert not _write(path, plan).failed
    assert not [column.name for column in _table(path).columns if column.name.startswith("GI ")]


def test_i14_the_gi_facts_never_become_frame_metadata(tmp_path):
    """F: display only. A processed source's frames (what Stitch, RSM and the other operations read) carry no GI
    column, and the result's own scan data has none, while its table shows them."""
    from xrd_tools.sources.nexus import ProcessedNexusSource
    path = tmp_path / "corrected.nexus"
    assert not _write(path, _plan(_spec())).failed
    assert any(column.name in GI_NAMES for column in _table(path).columns)
    source = ProcessedNexusSource(path)
    try:
        for label in (0, 1, 2):
            assert not [key for key in source.frame_for(label).metadata if str(key).startswith("GI ")]
    finally:
        close = getattr(source, "close", None)
        if close is not None:
            close()
    with h5py.File(path, "r") as handle:
        scan_data = handle["entry"].get("scan_data")
        names = () if scan_data is None else tuple(scan_data)
    assert not [name for name in names if str(name).startswith("GI ")]


@pytest.mark.parametrize(("error", "code"), [(OSError("gone"), "SOURCE_REVISION_CHANGED"),
                                             (KeyError("film_delta"), "METADATA_GI_RECORD_INVALID")])
def test_i14_a_record_read_failure_refuses_the_table(tmp_path, monkeypatch, error, code):
    """F: the record's read failing (the file gone or changed, or a broken record) refuses the table with a code,
    never escaping the operation."""
    from xrd_tools.analysis.scan_operations import AnalysisDisposition, MetadataTablePlan, run_metadata_table
    from xrd_tools.core.scan import SourceKind, SourceSpec
    from xrd_tools.sources.nexus import ProcessedNexusSource
    path = tmp_path / "corrected.nexus"
    assert not _write(path, _plan(_spec())).failed

    def fail(_self):
        raise error
    monkeypatch.setattr(ProcessedNexusSource, "gi_record", fail)
    table = run_metadata_table(MetadataTablePlan(SourceSpec(path, SourceKind.PROCESSED_NEXUS)))
    assert table.disposition is AnalysisDisposition.REFUSED and table.code == code
