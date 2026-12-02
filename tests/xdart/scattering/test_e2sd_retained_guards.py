"""Retained green guards for behavior accepted at the rejected E2-S tip."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import fabio
import numpy as np

from tests.xdart.scattering._e2sd_support import (
    admit_with_session,
    directory_start,
    write_poni,
)
from xdart.gui.tabs.scattering.adapters.source import FilesystemSourceAdapter
from xdart.gui.tabs.scattering.contracts import (
    AdmissionReceipt,
    SourceCapture,
    SourceObservationRequest,
    StartCapture,
)
from xdart.gui.tabs.scattering.events import RequestId
from xrd_tools.session.intent_store import RunIntentStore
from xrd_tools.session.run_configuration import RunIntent
from xrd_tools.sources.selection import DirectorySourceSpec

from tests.xdart.scattering._output_slots import written


def test_two_independent_tiff_series_keep_distinct_group_identity(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for prefix in ("alpha", "beta"):
        for index in (1, 2):
            fabio.tifimage.TifImage(
                data=np.full((4, 4), index, dtype=np.uint16)
            ).write(str(raw / f"{prefix}_{index:04d}.tif"))
    poni = tmp_path / "cal.poni"
    write_poni(poni)
    source = DirectorySourceSpec(raw, suffixes=(".tif",))
    intent = RunIntent(
        source_spec=source,
        poni_file=str(poni),
        save_path=str(tmp_path / "processed"),
        output_mode="Overwrite",
    )
    run_store = RunIntentStore(intent)
    snapshot = run_store.snapshot()
    request = RequestId(2)
    start = StartCapture(
        request, 1, snapshot, SourceCapture(request, 1, source)
    )

    receipt, session = admit_with_session(start)
    try:
        deferred = receipt.deferred_directory
        assert deferred is not None
        assert len(deferred.entries) == 2
        assert {
            tuple(candidate.path.name for candidate in entry.candidates)
            for entry in deferred.entries
        } == {
            ("alpha_0001.tif", "alpha_0002.tif"),
            ("beta_0001.tif", "beta_0002.tif"),
        }
        # The guard is DISTINCTNESS, and it still holds: alpha and beta keep
        # separate targets.  Only the spelling moved -- both now carry the
        # `Int 2D` slot this intent defaults to.
        assert {entry.target.name for entry in deferred.entries} == {
            written(tmp_path / "alpha.nexus", intent.processing_mode).name,
            written(tmp_path / "beta.nexus", intent.processing_mode).name,
        }
    finally:
        session.close()


def test_gi_folder_motor_catalogs_are_each_scans_own(
    tmp_path: Path,
) -> None:
    """A GI Folder intersects no catalog in its admission (maintainer, 2026-12-01: "per scan checks as they are
    processed"); each scan's own catalog is checked at its turn against the selected motor."""
    from tests.xdart.scattering._e2sd_support import admitted_at_turn

    _store, start = directory_start(tmp_path, motors=("halpha", "eta"))
    receipt, session = admit_with_session(start)
    try:
        assert receipt.gi_motor_choices is None
        outputs = admitted_at_turn(receipt, session)
        assert [output.item.group.motor_names for output in outputs] == [("halpha",), ("eta",)]
    finally:
        session.close()


def test_recursive_passive_observation_is_direct_only(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    nested = raw / "nested"
    nested.mkdir(parents=True)
    (raw / "direct.nxs").write_bytes(b"not opened")
    (nested / "hidden.nxs").write_bytes(b"not walked")
    source = DirectorySourceSpec(
        raw, recursive=True, suffixes=(".nxs",)
    )
    request = SourceObservationRequest(1, 0, source)
    adapter = FilesystemSourceAdapter()

    with patch("h5py.File", side_effect=AssertionError("passive HDF open")):
        observation = adapter.observe(request)

    assert observation.direct_child_count == 1
    assert observation.subdirectories_deferred is True
